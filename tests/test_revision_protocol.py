"""Regression cases for evidence routing and verified, conservative revision acceptance."""
import copy
import json
import unittest
from unittest.mock import patch
from test_refinement_loop import make_story, make_evaluation
from audio_drama.generator import ensure_segment_ids, Segment, _preserve_untouched_segments
from audio_drama.evaluator import (evaluate_story, _normalize_issue, _validate_revision_review,
    reconcile_revision_review, apply_evidence_caps, DIMENSION_WEIGHTS)
from audio_drama.review_protocol import PROTOCOL, normalize_protocol_issue, validate_refs, user_invariants
from audio_drama.orchestrator import _revision_phase, _accept_revision, _is_release_ready, run_loop


def story():
    return ensure_segment_ids(make_story('原稿'))


def issue(s, iid='old', severity='major'):
    return dict(issue_id=iid,status='confirmed',severity=severity,scope='segment',
        dimension='logic_coherence',issue_class='story_critical',audio_blocking=False,
        evidence='交接缺失',evidence_refs=[dict(segment_id=s.segments[1].segment_id,quote=s.segments[1].text)],
        action='明确交接',acceptance_check='人物持有物品有依据',
        edit=dict(operation='replace',target_ids=[s.segments[0].segment_id],instruction='修改前文交接'),
        replacement='',impact='high')


def ev(s, rows=None, score=4):
    e=make_evaluation(score);e.protocol_version=PROTOCOL;e.critical_issues=[]
    e.issues=[_normalize_issue(normalize_protocol_issue(r,s)) for r in (rows or [])]
    return e


def refs(s):
    return [dict(segment_id=s.segments[0].segment_id,quote=s.segments[0].text)]


def review(old, new, status='resolved', origin=None, linked=None):
    return dict(targets=[dict(issue_id='old',status=status,candidate_evidence_refs=refs(new),
                             candidate_issue_ids=linked or [],reason='核对前后交接')],
        candidate_issues=([dict(issue_id='new',origin=origin,previous_evidence_refs=refs(old),
                               candidate_evidence_refs=refs(new),reason='全文对照')] if origin else []),
        additional_regressions=[],summary='对照结论')


class ProtocolTests(unittest.TestCase):
    def test_local_fix_cannot_raise_unrelated_dimensions_without_evidence(self):
        from audio_drama.evaluator import _anchor_revision_scores
        old = story()
        new = copy.deepcopy(old)
        new.segments[0].text = '甲终于交出了钥匙'
        previous = ev(old, [issue(old)], 3.5)
        candidate = ev(new, [], 4.7)
        _anchor_revision_scores(old, new, previous, candidate, {'resolved_ids':['old']})
        for key, dim in candidate.dimensions.items():
            self.assertEqual(dim.score, 4.7 if key == 'logic_coherence' else 3.5)
        self.assertLess(candidate.overall_score, 4.7)

    def test_substitute_signal_cannot_satisfy_required_cause(self):
        from audio_drama.evaluator import _validate_audit
        s = story()
        premise = '指定声音必须实际改变动作'
        req = dict(requirement=premise, status='satisfied', evidence_refs=refs(s),
                   causal_test=dict(expected_trigger='声音', actual_trigger='手势', effect='上场',
                                    relation='substituted', evidence_refs=refs(s)))
        data = dict(requirements=[req], issues=[], checks=[
            dict(category=c,status='consistent',evidence_refs=refs(s))
            for c in ('causality','knowledge','requirements','speakability')])
        with self.assertRaisesRegex(ValueError,'因果证据结论'):
            _validate_audit(data, s, premise, '')
        req['causal_test']['relation'] = 'supported'
        req['causal_test']['actual_trigger'] = '声音'
        _validate_audit(data, s, premise, '')

    def test_last_signal_requires_final_evidence_and_matching_trigger(self):
        from audio_drama.evaluator import _validate_audit
        s = story()
        s.segments[0].text = '铃声与鼓点同时响。'
        s.segments[-1].text = '他盯着鼓槌，铃声成了陪衬。'
        premise = '最后一次铃声必须实际改变动作'
        test = dict(expected_trigger='铃声',actual_trigger='鼓槌',effect='上场',
                    relation='supported',evidence_refs=refs(s))
        req = dict(requirement=premise,status='satisfied',evidence_refs=refs(s),causal_test=test)
        data = dict(requirements=[req],issues=[],checks=[dict(category=c,status='consistent',
                    evidence_refs=refs(s)) for c in ('causality','knowledge','requirements','speakability')])
        with self.assertRaisesRegex(ValueError,'末次'):
            _validate_audit(data,s,premise,'')
        test['evidence_refs'] = [dict(segment_id=s.segments[-1].segment_id,quote=s.segments[-1].text)]
        with self.assertRaisesRegex(ValueError,'实际诱因不同'):
            _validate_audit(data,s,premise,'')

    def test_evidence_is_not_edit_target_and_outside_change_is_not_erased(self):
        old=story();row=normalize_protocol_issue(issue(old),old)
        self.assertEqual(row['segment_ids'],[2]);self.assertEqual(row['edit_segment_ids'],[1])
        new=copy.deepcopy(old);new.segments[0].text='补上交接'
        self.assertIs(_preserve_untouched_segments(old,new,[row],'detail'),new)
        new.segments[2].text='越界'
        with self.assertRaisesRegex(ValueError,'越界'):
            _preserve_untouched_segments(old,new,[row],'detail')
        self.assertEqual(new.segments[2].text,'越界')

    def test_insert_and_legacy_replacement_route_structural(self):
        s=story();e=ev(s,[issue(s)])
        self.assertEqual(_revision_phase(e),'detail')
        e.issues[0].edit['operation']='insert_after'
        self.assertEqual(_revision_phase(e),'structural')
        e.issues[0].edit={};e.issues[0].replacement='在31后插入独立旁白'
        self.assertEqual(_revision_phase(e),'structural')

    def test_stable_ids_survive_insertion_and_cannot_reorder_detail(self):
        old=story();new=copy.deepcopy(old)
        new.segments.insert(1,Segment('narration','narrator','交接'))
        ensure_segment_ids(new,old)
        self.assertEqual(new.segments[2].segment_id,old.segments[1].segment_id)
        self.assertNotIn(new.segments[1].segment_id,{s.segment_id for s in old.segments})
        new=copy.deepcopy(old);new.segments[0],new.segments[1]=new.segments[1],new.segments[0]
        with self.assertRaisesRegex(ValueError,'顺序'):
            _preserve_untouched_segments(old,new,[{'segment_ids':[1,2]}],'detail')

    def test_quote_must_match_its_own_segment(self):
        s=story()
        with self.assertRaisesRegex(ValueError,'不匹配'):
            validate_refs([dict(segment_id='s0001',quote=s.segments[1].text)],s)

    def test_preferences_uncertainty_and_nonblocking_audio_do_not_leak(self):
        s=story();rows=[]
        for status in ('preference','uncertain'):
            row=issue(s,status);row['status']=status;rows.append(row)
        row=issue(s,'audio');row['issue_class']='audio_critical';rows.append(row)
        row=issue(s,'style');row['issue_class']='text_only';rows.append(row)
        e=ev(s,rows,4.5);e.prompt_delta='自由反馈泄露';e.critical_issues=['自由总结']
        self.assertEqual(e.revision_payload(),[]);self.assertEqual(e.revision_feedback(),'')
        self.assertTrue(_is_release_ready(e))

    def test_user_invariants_are_only_original_requirements(self):
        self.assertEqual([r['constraint'] for r in user_invariants('物品交接清楚','甲是学徒')],
                         ['物品交接清楚','甲是学徒'])

    def verify(self, old, new, oe, ne, r):
        validated=_validate_revision_review(r,old,new,oe,ne)
        ne.revision_review=validated
        reconcile_revision_review(ne,oe,new,validated)
        return _accept_revision(oe,ne)[0]

    def test_actual_fix_accepted_despite_numeric_drop(self):
        old,new=story(),story();oe=ev(old,[issue(old)],4.5);ne=ev(new,[],4.0)
        self.assertTrue(self.verify(old,new,oe,ne,review(old,new)))

    def test_verifier_cannot_credit_rehearsal_as_terminal_repair(self):
        s = story()
        s.segments[0].text = '铃声响起，他出场。'
        s.segments[-1].text = '正式演出铃声只是陪衬。'
        previous = ev(s, [issue(s)])
        req = dict(requirement='最后一次铃声必须实际改变动作', issue_id='old',
                   status='violated', causal_test={'relation':'substituted'})
        previous.fact_audit = {'requirements':[req]}
        candidate = ev(s)
        candidate.fact_audit = {'requirements':[dict(req,status='satisfied')]}
        self.assertFalse(self.verify(s,s,previous,candidate,review(s,s)))
        self.assertEqual(candidate.revision_review['uncertain_ids'], ['old'])

    def test_linked_issue_severity_escalation_rolls_back_despite_other_repair(self):
        s = story()
        for before, after, expected in [('major','critical',False), ('minor','major',False),
                                        ('major','major',True), ('major','minor',True)]:
            with self.subTest(before=before, after=after):
                old = ev(s, [issue(s,'old','minor'), issue(s,'pending',before)])
                new = ev(s, [issue(s,'new',after)])
                check = review(s, s, origin='pre_existing')
                check['targets'].append(dict(check['targets'][0], issue_id='pending',
                    status='unresolved', candidate_issue_ids=['new']))
                self.assertEqual(self.verify(s, s, old, new, check), expected)
                if not expected:
                    self.assertEqual(new.revision_review['severity_escalations'],
                        [dict(old_id='pending', candidate_id='new', **{'from':before,'to':after})])

    def test_violated_requirement_requires_explicit_actionable_severe_issue(self):
        from audio_drama.evaluator import _validate_audit
        s = story()
        req = dict(requirement='交接', status='violated', issue_id='target',
                   reason='正文缺少交接', evidence_refs=issue(s)['evidence_refs'])
        for target, severity, valid in [('target','major',True), ('target','minor',False),
                                        ('missing','major',False), (None,'major',False)]:
            with self.subTest(target=target, severity=severity):
                data = dict(requirements=[dict(req,issue_id=target)],
                            issues=[issue(s,'target',severity), issue(s,'unrelated','critical')],
                            checks=[dict(category=c,status='consistent',evidence_refs=refs(s))
                                    for c in ('causality','knowledge','requirements','speakability')])
                if valid:
                    _validate_audit(data, s, '交接', '')
                else:
                    with self.assertRaisesRegex(ValueError,'issue_id'):
                        _validate_audit(data, s, '交接', '')

    def test_explicit_min_improvement_warns_and_preserves_result(self):
        s = story()
        with patch('audio_drama.orchestrator.evaluate_story',return_value=ev(s,[],4.5)):
            with self.assertWarns(DeprecationWarning):
                result = run_loop('测试',seed_story=s,min_improvement=1.0,verbose=False)
        self.assertTrue(result.passed)

    def test_new_severe_error_rejected_despite_numeric_gain(self):
        old,new=story(),story();oe=ev(old,[issue(old)],3);ne=ev(new,[issue(new,'new')],5)
        self.assertFalse(self.verify(old,new,oe,ne,review(old,new,origin='introduced')))
        self.assertEqual(ne.revision_review['introduced_severe_ids'],['new'])

    def test_new_discovery_of_existing_error_is_not_regression(self):
        old,new=story(),story();oe=ev(old,[issue(old)]);ne=ev(new,[issue(new,'new')])
        self.assertTrue(self.verify(old,new,oe,ne,review(old,new,origin='pre_existing')))
        self.assertFalse(_is_release_ready(ne))

    def test_unresolved_target_is_carried_when_grader_forgot(self):
        old,new=story(),story();oe=ev(old,[issue(old)]);ne=ev(new)
        self.assertFalse(self.verify(old,new,oe,ne,review(old,new,status='unresolved')))
        self.assertEqual(ne.issues[0].issue_id,'old')
        self.assertEqual(ne.issues[0].edit['operation'],'structural')
        self.assertLessEqual(ne.dimensions['logic_coherence'].score,3.9)

    def test_linked_unresolved_issue_preserves_explicit_lineage(self):
        old,new=story(),story();oe=ev(old,[issue(old)]);ne=ev(new,[issue(new,'new')])
        self.assertFalse(self.verify(old,new,oe,ne,review(old,new,status='unresolved',
                                                       origin='pre_existing',linked=['new'])))
        self.assertEqual([i.issue_id for i in ne.issues],['new'])
        self.assertEqual(ne.revision_review['targets'][0]['candidate_issue_ids'],['new'])

    def test_additional_regression_and_uncertainty_prevent_acceptance(self):
        old,new=story(),story();oe=ev(old,[issue(old)])
        r=review(old,new);r['additional_regressions']=[issue(new,'extra','critical')]
        ne=ev(new)
        self.assertFalse(self.verify(old,new,oe,ne,r))
        self.assertIn('extra',ne.revision_review['introduced_severe_ids'])
        self.assertFalse(self.verify(old,new,oe,ev(new),review(old,new,status='uncertain')))
        self.assertFalse(_accept_revision(oe,ev(new))[0])

    def test_missing_target_or_bad_evidence_rejected(self):
        old,new=story(),story();oe=ev(old,[issue(old)]);ne=ev(new)
        r=review(old,new);r['targets']=[]
        with self.assertRaises(ValueError):_validate_revision_review(r,old,new,oe,ne)
        r=review(old,new);r['targets'][0]['candidate_evidence_refs'][0]['quote']='不存在'
        with self.assertRaises(ValueError):_validate_revision_review(r,old,new,oe,ne)

    def test_caps_are_logged_and_recompute_weighted_score(self):
        s=story();e=ev(s,[issue(s)],4.5);apply_evidence_caps(e)
        self.assertEqual(e.dimensions['logic_coherence'].score,3.9)
        self.assertEqual(e.score_adjustments[0]['raw_score'],4.5)
        self.assertEqual(e.overall_score,round(sum(e.dimensions[k].score*w for k,w in DIMENSION_WEIGHTS.items()),2))

    def test_three_stage_evaluator_uses_text_evidence(self):
        s=story();audit=dict(issues=[],requirements=[dict(requirement='测试',status='satisfied',evidence_refs=refs(s))],
             checks=[dict(category=c,status='consistent',evidence_refs=refs(s)) for c in
                     ('causality','knowledge','requirements','speakability')])
        from audio_drama.evaluator import PREMISE_DIMENSION_WEIGHTS
        grade=dict(dimensions={k:dict(score=4.5,comment='正文成立',evidence_refs=refs(s))
                               for k in PREMISE_DIMENSION_WEIGHTS},issues=[],strengths=[])
        with patch('audio_drama.evaluator.llm_chat',side_effect=[('',json.dumps({'state_tracks':[], 'issues':[]})),('',json.dumps(audit)),('',json.dumps(grade))]) as call:
            e=evaluate_story(s,metric_profile="legacy",premise='测试',client=object(),model='fake')
        self.assertEqual(call.call_count,3);self.assertEqual(e.protocol_version,PROTOCOL)
        self.assertEqual(e.overall_score,4.5)

    def test_missing_causal_record_receives_validated_focused_review(self):
        from audio_drama.evaluator import PREMISE_DIMENSION_WEIGHTS
        s = story()
        premise = '口令触发上场'
        audit = dict(issues=[],requirements=[dict(requirement=premise,status='satisfied',evidence_refs=refs(s))],
                     checks=[dict(category=c,status='consistent',evidence_refs=refs(s))
                             for c in ('causality','knowledge','requirements','speakability')])
        trace = dict(expected_trigger='口令',actual_trigger='口令',effect='上场',relation='supported',
                     reason='按口令行动',evidence_refs=refs(s))
        grade = dict(dimensions={k:dict(score=4.5,comment='核验',evidence_refs=refs(s))
                                 for k in PREMISE_DIMENSION_WEIGHTS},issues=[],strengths=[])
        outputs = [dict(state_tracks=[],issues=[]),audit,trace,grade]
        with patch('audio_drama.evaluator.llm_chat',side_effect=[('',json.dumps(o)) for o in outputs]):
            result = evaluate_story(s,metric_profile="legacy",premise=premise,client=object(),model='fake')
        self.assertEqual(result.fact_audit['requirements'][0]['causal_test']['actual_trigger'], '口令')

    def test_rejected_memory_propagates_and_no_audio_gate_skips_plot(self):
        s=story();bad=copy.deepcopy(s);bad.segments[0].text='失败改法'
        first=ev(s,[issue(s)]);candidate=ev(bad,[issue(bad)])
        with patch('audio_drama.orchestrator.refine_story',return_value=(bad,'','')) as refiner, \
             patch('audio_drama.orchestrator.evaluate_story',side_effect=[first,copy.deepcopy(candidate),copy.deepcopy(candidate)]), \
             patch('audio_drama.orchestrator.verify_revision',side_effect=ValueError('证据核验失败')):
            result=run_loop('原始要求',seed_story=s,max_iterations=4,verbose=False,no_op_gate=True)
        self.assertEqual(len(result.iterations),3);self.assertIs(result.story,s)
        a,b=refiner.call_args_list
        self.assertNotEqual(a.kwargs['feedback_delta'],b.kwargs['feedback_delta'])
        self.assertIn('失败改法',b.kwargs['feedback_delta'])
        self.assertIn('证据核验失败',b.kwargs['feedback_delta'])
        self.assertEqual(a.kwargs['invariants'][0]['constraint'],'原始要求')

    def test_no_forced_revision_without_evidence(self):
        s=story()
        with patch('audio_drama.orchestrator.evaluate_story',return_value=ev(s,[],3.8)), \
             patch('audio_drama.orchestrator.refine_story') as refiner:
            result=run_loop('p',seed_story=s,min_iterations=3,verbose=False)
        refiner.assert_not_called();self.assertEqual(len(result.iterations),1)
        self.assertFalse(result.passed);self.assertIn('无确证',result.stop_reason)

    def test_closure_gap_requires_a_diagnosis_and_literal_evidence(self):
        from audio_drama.evaluator import _validate_closure
        s=story()
        data={'state_tracks':[{'entity':'物品','events':[{'kind':'planned','state':'准备交接',
              'evidence_refs':refs(s)}],'ending_status':'gap'}],'issues':[]}
        with self.assertRaisesRegex(ValueError,'断点'):
            _validate_closure(copy.deepcopy(data),s)
        row=issue(s);row['evidence_refs']=refs(s);data['issues']=[row]
        self.assertEqual(_validate_closure(copy.deepcopy(data),s)['state_tracks'][0]['events'][0]['kind'],'planned')
        data['state_tracks'][0]['events'][0]['evidence_refs'][0]['quote']='虚构交接'
        with self.assertRaisesRegex(ValueError,'不匹配'):
            _validate_closure(data,s)

    def test_balance_failure_is_not_retried(self):
        import httpx
        from openai import APIStatusError
        from audio_drama.generator import generate_story
        response=httpx.Response(402,request=httpx.Request('POST','https://example.test'))
        error=APIStatusError('Insufficient Balance',response=response,body={})
        with patch('audio_drama.evaluator.llm_chat',side_effect=error) as call:
            with self.assertRaises(APIStatusError):
                evaluate_story(story(),client=object(),model='fake')
        self.assertEqual(call.call_count,1)
        with patch('audio_drama.generator.llm_chat',side_effect=error) as call:
            with self.assertRaises(APIStatusError):
                generate_story('p',client=object(),model='fake')
        self.assertEqual(call.call_count,1)


if __name__=='__main__':unittest.main()

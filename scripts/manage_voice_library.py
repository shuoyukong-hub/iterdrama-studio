#!/usr/bin/env python3
"""Build/import/search a provenance-aware local catalogue. Makes no API calls."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from audio_drama.voice_library import build_local_catalog, import_doubao, filter_voices


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Do not silently overwrite curated labels or review results.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('build-local')
    p.add_argument('--output', required=True)
    p.add_argument('--audit', required=True)
    p = subs.add_parser('import-doubao')
    p.add_argument('--input', nargs='+', required=True, help='ListSpeakers JSON responses, including all desired pages')
    p.add_argument('--output', required=True)
    p = subs.add_parser('search')
    p.add_argument('--catalog', required=True)
    p.add_argument('--gender', choices=['male', 'female', 'neutral', 'unknown'])
    p.add_argument('--age')
    p.add_argument('--query', default='')
    p.add_argument('--include-pending', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'build-local':
            if Path(args.output).resolve() == Path(args.audit).resolve():
                raise ValueError('Output and audit paths must differ')
            if Path(args.output).exists() or Path(args.audit).exists():
                raise FileExistsError('Use new paths to preserve existing reviews')
            data, audit = build_local_catalog(ROOT)
            save(args.output, data); save(args.audit, audit)
            print(json.dumps({k:v for k,v in audit.items() if k != 'entries'}, ensure_ascii=False))
        elif args.command == 'import-doubao':
            pages=[]
            for path in args.input:
                raw=json.loads(Path(path).read_text(encoding='utf-8'))
                pages.extend(raw if isinstance(raw, list) else [raw])
            data=import_doubao(pages)
            save(args.output,data)
            print(f"Imported {len(data['voices'])} voices; pending audition/account verification")
        else:
            data=json.loads(Path(args.catalog).read_text(encoding='utf-8'))
            rows=filter_voices(data,gender=args.gender,age=args.age,query=args.query,include_pending=args.include_pending)
            print(json.dumps(rows,ensure_ascii=False,indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'错误：{exc}\n')

if __name__ == '__main__': main()

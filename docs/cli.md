# 用命令行生成、评审和配音

[项目首页](../README.md) · [Windows 图解](workbench.md) · [命令行入口](../scripts/run_audio_drama.py)

以下命令从源码根目录执行，使用已经激活的 Python 3.10 或更新版本的虚拟环境。每个示例使用自己的输出文件名。处理已有作品前，请保留一份备份。

## 1 先验证本地环境

```powershell
python -m pip install -r requirements.txt
python scripts/run_audio_drama.py --version
python scripts/run_audio_drama.py --from-json docs/examples/voice_check.json --no-audio --story-out output/story.json
python scripts/check_project.py
```

第三条命令应读入两位角色、六个片段并写出 `output/story.json`。指定 `--from-json` 且没有 `--revise` 时保留正文。再加上 `--no-audio` 就只做本地检查。对于新梗概，`--no-audio` 只跳过语音，写作和评审仍会调用模型。

## 2 按任务设置服务

| 任务 | 写作与导演 | 评审与核验 | 本机 Breeze 服务 |
| --- | :---: | :---: | :---: |
| 校验已有 JSON | 无需 | 无需 | 无需 |
| 从梗概生成初稿，`--fast --no-audio` | 需要 | 无需 | 无需 |
| 对已有稿运行一轮评审，`--revise --max-iters 1 --no-audio` | 无需改稿 | 需要 | 无需 |
| 从梗概生成并执行反馈循环，`--no-audio` | 需要 | 需要 | 无需 |
| 给定稿做中性配音，`--neutral` | 无需 | 无需 | 需要 |
| 给定稿重新规划演绎并配音，`--replan` | 需要 | 无需 | 需要 |

命令行使用进程环境变量和源码根目录下的 `.env` 文件，进程变量优先。请先看 [示例配置](../.env.example)。如已有 `.env`，请在原文件中调整，避免覆盖。脚本不使用工作台的 Codex 登录或 Windows 凭据。

- `WRITER_MODEL`、`WRITER_BASE_URL` 和 `WRITER_API_KEY` 对应写作、修订和导演。
- `EVALUATOR_MODEL`、`EVALUATOR_BASE_URL` 和 `EVALUATOR_API_KEY` 对应评审、事实检查和修订核验。评审地址需要显式填写，只有密钥无法指定服务。
- 本机兼容接口可用 `http://127.0.0.1:8000/v1`，模型名与本机服务一致。无鉴权时清空对应密钥。云端服务请使用受信任的 HTTPS 地址。多轮修订、核验、重试会产生多次请求。
- Breeze 地址可通过 `--breeze-url` 或进程变量 `BREEZE_URL` 指定。语音模型和推理服务单独安装，具体接口见 [Breeze 配置](breeze.md)。

## 3 从梗概生成一份可追溯的剧本

以下 PowerShell 命令中的反引号用于续行，后面不能留空格。

```powershell
python scripts/run_audio_drama.py `
  --premise "录音室里，第一次试音的阿青想把最后一句问话说得自然些" `
  --characters "小夏(男,成年,简洁,录音师),阿青(女,成年,自然,试音员)" `
  --requirements "小夏先确认听得清，再请阿青放慢语速。阿青第二次只重复问句。" `
  --word-count 800 --max-iters 5 --no-audio `
  --story-out output/retained.json --review-out output/review.json
```

`retained.json` 是本次保留稿，适合直接配音。`review.json` 是可导入工作台的评审工程，包含题面、历史候选、评审和保留决定。想先只写一稿，可去掉 `--review-out` 及其路径，加上 `--fast`。若要在同一次任务中继续配音，移除 `--no-audio` 并指定 `-o output/play.wav`。增加 `--require-pass` 后，未达标会保留文本、停止合成并返回退出码 3。

## 4 复核保留稿，再决定是否继续修订

```powershell
python scripts/run_audio_drama.py --from-json output/review.json --revise --max-iters 1 --no-audio --story-out output/checked.json --review-out output/check.json
python scripts/run_audio_drama.py --from-json output/review.json --revise --whole-revision --max-iters 3 --no-audio --story-out output/next.json --review-out output/next-review.json
```

两条命令都从同一份工程出发。第一条只评审。第二条最多三轮，第一轮评审起始稿，剩余轮次可用于改稿。没有显式指定时沿用工程已保存的参数。`--whole-revision` 选择主动整体改稿，`--targeted-revision` 选择定点与分步修订，`--focused-revision` 使用旧版定向修订。三者只选一个。

## 5 只给定稿配音

确认本机 Breeze 服务已启动后，使用同一份短稿试两种方式。第一条跳过导演，第二条重新预测曲线并规划台词。需要先听自己选定的声音时，给命令加上 `--voices` 和[参考音色表](breeze.md)的本机路径。

```powershell
python scripts/run_audio_drama.py --from-json docs/examples/voice_check.json --neutral -o output/neutral.wav
python scripts/run_audio_drama.py --from-json docs/examples/voice_check.json --replan -o output/directed.wav
```

- 未提供参考音色表时，Breeze 路径会根据角色信息设计参考音。自备的表以发声人姓名为键，旁白使用 `narrator`。每个音色需要录音与准确原文。
- `*.wav.manifest.json` 保存配音计划、片段及合成摘要。`--plan` 可载入已选计划，`--replan` 重新规划，`--neutral` 使用中性计划。这三个选项互斥。`--no-resume` 跳过已合成片段缓存。
- 使用旧选声接口时，`SPEAKER_REGISTRY_PATH` 指向包含 `speaker_registry` 的 JSON，录音相对这份表所在目录解析。独立特征表通过 `SPEAKER_REGISTRY_V2_PATH` 指定。Breeze 按画像设计音色不需要这两份文件。

## 6 验收与排查

`python scripts/run_audio_drama.py --help` 列出所有选项。Windows 构建及自检见[构建说明](../desktop/构建说明.txt)。需要额外声学分析时，可安装 `python -m pip install ".[analysis]"`。推理服务、模型与特定语音后端需要各自的运行环境。

遇到异常先区分发生在文本生成、评审还是语音阶段。回报问题时尽量提供可复现的小剧本、使用的选项、版本和脱敏后的错误信息。请检查日志和生成的工程内容，避免附上密钥、私有路径、未发布正文或参考音。

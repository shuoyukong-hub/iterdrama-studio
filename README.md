# IterDrama · 中文有声剧创作工作台

IterDrama 把故事梗概写成多人对白。你可以用**反馈循环**逐轮核对剧情，再用**全剧情绪曲线**安排每个角色的声音和表演。你也可以导入自己的剧本，只用其中的改稿或配音功能。

**Windows 工作台 2.0.4**　·　[快速开始](#快速开始)　·　[八个页面图解](docs/workbench.md)　·　[命令行用法](docs/cli.md)　·　[更新说明](docs/release-2.0.4.md)　·　[MIT 许可](LICENSE)

**离线看图**　如果网页上的截图加载不出来，可以[下载源码 ZIP](https://github.com/shuoyukong-hub/iterdrama-studio/archive/refs/heads/main.zip)，完整解压后双击 `docs/workbench.html`。用左右方向键翻页，点击截图放大，无需安装 Python。

![配音工作室显示录音室试音的 6 段台词、情绪曲线以及第 5 段的强度、语速和停顿](docs/screenshots/studio.png)

*配音工作室中的《录音室试音》。图中曲线和第 5 段参数由人手工设置，用于展示操作位置。练习稿默认使用中性演绎，尚未合成音频。*

## 同一句话，怎么演两次？

试音员阿青数完“一，二，三”，问录音师“这样听得清吗？”录音师请她慢一点。她又问了一次，这回是“这样，听得清吗？”

这六段练习稿可以用来试两件事。一是把数数和问话拆开，单独控制问句前的停顿。二是保留阿青的音色，只把第二次问话放慢。你可以先在版本对比里核实文字和说话人，再到配音工作室试听两种读法。

| 剧本编辑 · 选择要拆分的台词 | 版本对比 · 核对分段与说话人 |
| :---: | :---: |
| [![编辑前阿青的数数和问话在同一段](docs/screenshots/editor.png)](docs/screenshots/editor.png) | [![保存后对照拆分前后的台词，红色是原段，绿色是拆出的两段](docs/screenshots/compare.png)](docs/screenshots/compare.png) |

## 快速开始

### 在 Windows 打开工作台

准备 64 位 Python 3.10 和 Git，在 PowerShell 中运行以下命令。也可以[下载源码 ZIP](https://github.com/shuoyukong-hub/iterdrama-studio/archive/refs/heads/main.zip)，解压后在项目根目录从创建虚拟环境那一步开始。

```powershell
git clone https://github.com/shuoyukong-hub/iterdrama-studio.git
cd iterdrama-studio
py -3.10 -m venv .venv
$python = (Resolve-Path .venv\Scripts\python.exe).Path
& $python -m pip install -r desktop\requirements-win.txt
& $python desktop\main.py
```

### 不配置模型也能试用

1. **打开练习稿。** 在作品首页点「打开练习稿」，载入 [《录音室试音》](docs/examples/voice_check.json)。它有两名对白角色、一位旁白，初始状态为待评审。
2. **比较自己的修改。** 在「剧本编辑」选第 3 段，把光标放在“三。”之后，点击「拆分」，再点「保存版本」。打开「版本对比」，选择导入稿和新保存的版本，勾选「只看差异」。
3. **试一次交付。** 点击右上角「导出作品」。可先导出 TXT、DOCX、工程 JSON 或 HTML 报告。生成当前整剧后，还能导出 WAV、MP3 和 SRT 字幕。

安装完依赖后，上述步骤均可离线完成。练习稿使用中性演绎，评分和情绪曲线要在连接模型后生成。[查看完整操作图解 →](docs/workbench.md)

## 从梗概到成品

| 你现在有什么 | 从哪里开始 | 接下来做什么 |
| --- | --- | --- |
| 一个故事点子 | 创作配置 | 分开写梗概、人物与可核对的验收要求。关掉「生成后自动评审」可以先看初稿 |
| 已有剧本 | 作品首页 → 导入剧本 | 导入 TXT 或 JSON，确认旁白、对白和角色，再补充题面 |
| 一份想改的稿子 | 反馈评审 → 版本对比 | 只想听取意见就选「重新评审」。需要实际改稿时选「继续自动优化」 |
| 已经定稿的台词 | 角色画像 → 配音工作室 | 给每个发声人选声，规划演绎，试听关键句，确认后合成整剧 |
| 已经合成的作品 | 配音工作室 → 配音质检 | 检查漏读、读音和强度异常，比较候选，复听后选用或保留原版 |

### 剧本反馈循环

写作模型和评审模型分开配置。评审先检查题面、事件先后、人物知情范围和结尾，再给出带原文证据的修订任务。写作模型据此改稿，核验阶段检查任务是否完成、已成立的事实是否被破坏、有没有引入新问题。

- 新工程默认最多 **5 轮，含初稿**。允许提前结束。回滚的候选仍保存在历史中，下一轮从实际保留的版本继续。
- 八项等权，分别看冲突、动机、角色口吻、对白、节奏、情绪、收束和纯听可懂性。默认判定均分至少 **4.0 / 5**，每项至少 3，纯听可懂性至少 4。严重问题、硬要求、事实和篇幅另行核验。
- **单稿原分**反映当次读稿，**判定分**用于修订决策。曲线实线连接各轮保留分，红点可回看未采纳的候选。改动正文或验收条件后，历史分数仍可查阅，当前稿需要重新评审。

[查看改稿策略](docs/text_revision.md) · [查看评分分档、核验与回滚规则](docs/evaluate8.md)

### 全剧情绪曲线和逐句导演

导演先在全剧设置 12 个情绪节点，再结合角色画像、邻近台词和该角色之前的状态，为每段安排演法。你可以在同一条时间线上逐句检查、试听、修改和重配。

例如，保持练习稿原有的 6 段，选中第 5 段阿青的第二次问话，把语速调到 0.92 倍、强度调到 0.40。保存演绎，再回到第 3 段，比较两句的语气。若已经拆分过台词，按说话人和文本找回这两句即可。试听需要先配置语音服务和对应的声音。

Breeze 路径还会区分现场说话、电话和录音回放。只有找到唯一、音色一致的录制来源时，回放才会关联原句。可选的普通话质检会标出疑似漏读和发音异常，保留原音和局部重配候选供比较。

[查看 Breeze 接口和音色设置](docs/breeze.md) · [查看整剧质检与手动选用](docs/voice_review.md)

## 如何接入自己的模型

在「系统设置」分别配置各项。只需准备当前任务用到的服务。

| 任务 | 新装工作台默认值 | 可替换方式 |
| --- | --- | --- |
| 写作、修订、曲线和逐句导演 | `deepseek-v4-flash` | 填写兼容 Chat Completions 的模型名、地址和对应密钥 |
| 评审、事实核查与修订核验 | 本机 Codex CLI 请求 `gpt-6-sol` | 改选「API / 本机接口」，单独设置评审模型 |
| 声音设计、试听与整剧合成 | 本机 Breeze TTS 2，`http://127.0.0.1:7860` | 在「模型与运行环境」配置本机服务或其他后端，也可使用豆包 |

**文本模型。** 本机兼容服务可填 `http://127.0.0.1:8000/v1` 和服务端实际模型名。无鉴权时将对应密钥留空。远程接口使用 HTTPS。工作台将密钥按接口地址存入 Windows 凭据管理器。选择 Codex 通道需要本机安装并使用 ChatGPT 账号登录 Codex，模型可用性取决于账号。该通道不可用时评审会停止，切换 API 需手动选择。

**声音。** Breeze 推理服务与模型需单独部署。在「角色画像」按画像设计音色，或导入本人或已获授权的单人录音，建议 3–15 秒，并填写准确原文。记得给旁白选声。切换后端后需重新确认角色绑定。[其他本地后端与参考语音库](desktop/本地语音克隆.txt)

**费用与数据。** 底部「下一步」只做页面导航。连接测试、生成、评审、导演和在线语音可能发出请求并消耗相应服务额度。选择本机 TTS 后，写作和评审仍沿用各自的配置。使用私密文稿前请先核对这三处设置。

## 命令行与开发

已有 Python 3.10 或更高版本时，可在独立虚拟环境里只安装命令行依赖。下面的示例只校验并另存现有短稿，无需模型和语音服务。

```powershell
python -m pip install -r requirements.txt
python scripts/run_audio_drama.py --from-json docs/examples/voice_check.json --no-audio --story-out output/story.json
```

预期显示「《录音室试音》　2 位角色　6 段」。命令行与桌面设置分开，在线评审需要显式填写 `EVALUATOR_BASE_URL`。[从梗概生成、续评和配音的完整命令](docs/cli.md) · [环境变量示例](.env.example)

| 代码位置 | 负责的功能 |
| --- | --- |
| [desktop](desktop) | Windows 界面、作品库、任务恢复、版本比较、导出 |
| [src/audio_drama](src/audio_drama) | 剧本结构、生成、反馈修订、评审核验与保留稿 |
| [src/emotion_arc](src/emotion_arc) | 情绪曲线、角色选声、场景判断、逐句演绎 |
| [src/dialogue](src/dialogue) | 语音后端、声音处理和配音质检 |
| [scripts](scripts) · [tests](tests) | 命令行入口、离线检查和回归测试 |

<details>
<summary>运行离线回归和构建 Windows 免安装版</summary>

在项目根目录运行 `python scripts/check_project.py` 可检查核心逻辑和命令行。完整桌面检查请使用安装了 Windows 依赖的虚拟环境。每次指定新的报告目录。

```powershell
$python = (Resolve-Path .venv\Scripts\python.exe).Path
& $python scripts\check_project.py --desktop --report-dir output\check-01
& .\desktop\build.ps1 -Python $python -PortableOnly
& $python scripts\check_project.py --desktop --exe desktop\dist\IterDrama\IterDrama.exe --report-dir output\check-02
```

免安装版需保留 `desktop\dist\IterDrama` 整个文件夹。没有示例 WAV 时，自检在独立临时作品中使用四秒测试音检查播放、字幕和导出。这项检查只验证软件功能。安装包构建与环境要求见 [Windows 构建说明](desktop/构建说明.txt)。

</details>

## 许可与反馈

本仓库中作者有权授权的软件源码与配套文档采用 [MIT 许可证](LICENSE)。使用、修改或再分发时请保留版权及许可声明。第三方依赖、模型权重、在线服务、录音和其他独立素材依其各自条款使用。公开源码不包含模型权重、私人音色库或账号凭据。

[提交问题](https://github.com/shuoyukong-hub/iterdrama-studio/issues)时，请附版本、复现步骤和脱敏后的最小剧本。请勿提交密钥、完整配置、私人录音或未经许可的剧本。

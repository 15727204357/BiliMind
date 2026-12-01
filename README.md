<div align="center">
  <img src="docs/pic/banner.svg" alt="BiliMind" width="720">
  <p><strong>把长视频变成能直接阅读、追问和复习的学习材料。</strong></p>
  <p>B 站 · YouTube · 本地视频</p>
  <p><a href="#快速开始">快速开始</a> · <a href="#界面预览">界面预览</a> · <a href="#cli-与-agent-skill">CLI 与 Agent Skill</a> · <a href="#文档">文档</a></p>
</div>

BiliMind 面向没有时间看完长教程和录屏的人。导入视频后，先扫一遍知识卡片，点开需要的章节读完整笔记。遇到没懂的地方，选中文字直接问。需要核对时，再打开对应的转写、截图或原片。

## 学习流程

1. **快速找到值得学的内容。** 知识卡片提炼概览、要点和章节。章节可以跳到对应笔记小节，也能定位原视频。
2. **用笔记直接学。** 长笔记按章节保留推导、例子和适用条件。图文笔记把关键画面放回相关小节。切换图文和纯文本、离开后再打开，都能回到对应阅读位置。
3. **读到哪，问到哪。** 选中笔记里的句子点「问这段」。回答可以展开来源转写和截图。B 站全集笔记会区分分 P 摘要与原转写，并提供相应的分 P 跳转。
4. **复习和带走。** 用思维导图查看概念关系，通过知识库跨视频检索和问答，或将当前阅读版本导出为 Markdown / Obsidian 笔记。

## 界面预览

### 知识卡片与章节

![BiliMind 知识卡片概览与章节入口](docs/pic/learning-cards.png)

### 图文笔记与就地追问

![BiliMind 图文笔记中的小节目录和关键画面](docs/pic/learning-note.png)

![BiliMind 选文追问，展开回答引用的原转写](docs/pic/learning-ask.png)

截图来自当前代码构建的应用，内容为演示数据。

## 快速开始

### 桌面端

1. 从 [GitHub Releases](https://github.com/15727204357/BiliMind/releases) 下载 Windows 或 macOS 安装包。
2. 在设置页配置转写和语言模型。要生成视觉理解型图文笔记，可另行配置视觉模型。
3. 粘贴 B 站或 YouTube 链接，或导入本地视频。B 站登录可用桌面端内置的扫码功能。

笔记、任务和知识库索引保存在本机。使用云端转写、文本或视觉模型时，对应的音频、文本或画面会按配置发给所选服务商。

### 从源码运行

需要 Python 3.12、Node.js 22.12+ 和 `uv`。需要处理本地视频或抽帧时，请确保系统能找到 FFmpeg。

```bash
uv sync --python 3.12 --all-packages
npm ci --prefix apps/desktop
npm run dev
```

要在浏览器查看服务内置的界面，可以先运行 `npm run build:web`，再按[配置文档](docs/configuration.md)启动服务。

## CLI 与 Agent Skill

桌面端运行时，CLI 可以复用其任务和配置。独立使用时先运行 `bilimind env setup`，再用 `bilimind --setting` 配置服务。

```bash
npm install -g bilimind
bilimind summarize "https://www.bilibili.com/video/BV1xxxx"
bilimind brief "https://www.bilibili.com/video/BV1xxxx"
bilimind transcribe ./tutorial.mp4 --output transcript.txt
```

Codex、Claude、Cursor 等 Agent 可安装仓库内的 Skill：

```bash
npx skills add https://github.com/15727204357/BiliMind --skill bilimind-video-understanding
```

## 文档

| 文档 | 内容 |
| --- | --- |
| [CLI 使用指南](docs/cli.md) | 命令、输出格式和独立环境 |
| [Agent Skill](docs/skills/README.md) | 安装、更新与调用 |
| [配置说明](docs/configuration.md) | 模型服务、环境变量和部署 |
| [文档索引](docs/README.md) | 其他使用资料 |

问题和建议欢迎提交到 [GitHub Issues](https://github.com/15727204357/BiliMind/issues)。项目采用 [MIT License](LICENSE)。

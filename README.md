<div align="center">
  <img src="docs/pic/banner.svg" alt="BiliMind" width="720">
  <p><strong>把长视频变成能直接阅读、追问和复习的学习材料。</strong></p>
  <p>B 站 · YouTube · 本地视频</p>
  <p><a href="#快速开始">快速开始</a> · <a href="#界面预览">界面预览</a></p>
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

启动 Docker 后，在项目根目录构建镜像并运行容器。镜像包含 Web 界面和 FFmpeg。

```bash
docker build -t bilimind:local .
docker run -d --name bilimind \
  -p 127.0.0.1:3838:3838 \
  -v bilimind-data:/data \
  bilimind:local
```

在浏览器打开 [http://localhost:3838](http://localhost:3838)。首次进入时，从容器读取访问密钥，并把 `access_token` 的值填入页面。

```bash
docker exec bilimind cat /data/auth.json
```

在设置页配置转写和语言模型，再粘贴 B 站或 YouTube 视频链接。需要识别关键画面的图文笔记可以另行配置视觉模型。笔记、任务和索引保存在本机的 `bilimind-data` 数据卷。

模型服务、环境变量和部署设置见[配置说明](docs/configuration.md)。

问题和建议欢迎提交到 [GitHub Issues](https://github.com/15727204357/BiliMind/issues)。项目采用 [MIT License](LICENSE)。

# HDX / FZMotion 协议资料

本目录保存数据采集工作流使用的 FZMotion 资产帧描述文件，来源为
`Hand_Motion/Hand_data/resources/sdk/hdx/fzmotion/`。

- `fzmotion/LusterFrameStruct.desc`：采集进程通过 Protobuf 动态消息接口读取的编译描述文件。
- `fzmotion/LusterFrameStruct.proto`：原始协议定义。
- `fzmotion/schema_source.json`：SDK 压缩包、proto 成员与哈希记录。
- `fzmotion/README.md`：协议字段、描述文件生成方式和采集约束。

采集入口见 [workflow/capture/README.md](../../workflow/capture/README.md)。

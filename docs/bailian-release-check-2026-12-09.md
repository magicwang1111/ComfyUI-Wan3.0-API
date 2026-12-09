# 百炼 HappyWan 正式模型验证

使用现有百炼工作空间配置及 Wan3 请求格式，分别向 `happywan`、`happywan-prime` 提交一条文生视频任务。参数：480P、16:9、2 秒、audio=false、prompt_extend=false；提示词为湖面晨光。每个模型只提交一次，轮询均按原 task_id 进行。

| 模型 | Task ID | 最终状态 | 观测耗时 |
|---|---|---|---|
| happywan | 3dab9d05-a81b-4558-ac77-277b6634a7b0 | SUCCEEDED | 136.2 秒 |
| happywan-prime | cc54da3c-5714-48ae-9f08-8894d8f65b04 | SUCCEEDED | 45.6 秒 |

两条结果均已下载，ffprobe 验证为 H.264、854×480、24 fps、2.041667 秒，无音轨。服务端 usage 均报告 2 秒输出、0 秒输入、1 个视频。耗时包含轮询间隔，单次样本不能用于模型性能比较。没有核验具体扣费金额。

HappyWan 和 HappyWan Prime 是独立模型系列，不是 Wan3 的新名字。此前误改的 Wan3 百炼映射已完全还原，仍为 `3.0 → wan3.0-video`、`3.0-prime → wan3.0-video-prime`。现在更新的是独立 HappyWan 节点：新增 `model=happywan / happywan-prime`，默认 `happywan`，保留旧工作流内部节点 ID。Account Manager 的 HappyWan 请求指纹纳入 model，旧版无 model 字段的请求保留原指纹。

可复用 `scripts/happywan_model_smoke.py --state outputs/UNIQUE.json --confirm-paid` 通过 HappyWan 参数格式测试这两个付费模型；`--provider opc --models ...` 指定 OPC 及其模型代码。同一状态文件再次提交会被拒绝，`--resume` 仅查询已有 task_id。状态文件保存在忽略目录，含结果临时链接，不应提交到 Git。

## 使用独立 HappyWan 客户端的第二轮请求

第二轮不发送 Wan3 的 `prompt_extend`，发送 HappyWan 的 `reference_task_type=auto`，每个模型各提交一次 2 秒 480P 无音频任务：

- happywan：`cdf50f67-d0f5-495d-b249-f30ecc888637`，SUCCEEDED，观测耗时 166.4 秒。
- happywan-prime：`84487cff-3ccc-4d92-a20b-802d6205fc2f`，SUCCEEDED，观测耗时 45.6 秒。

两条成品均已下载并通过 ffprobe 校验：H.264、854×480、24 fps、2.041667 秒、无音轨；文件大小分别为 888253 和 763280 字节。

此测试未覆盖图片/视频参考输入、长视频、音频、编辑或延长模式，也未验证其他工作空间及区域权限。

## OPC 实际请求

当前 OPC 账号的 `GET /v1/models` 仅返回 `qwen/wan3.0-video/v1` 和 `qwen/wan3.0-video-prime/v1`。实际生成端点测试：

| 请求模型名 | HTTP | 结果 |
|---|---|---|
| qwen/happywan/v1 | 403 | B.Permission.ModelNotFoundException |
| qwen/happywan-prime/v1 | 403 | B.Permission.ModelNotFoundException |
| happywan | 400 | B.Request.InvalidModelFormatException |
| happywan-prime | 400 | B.Request.InvalidModelFormatException |

均在提交阶段被拒绝，没有返回 task_id。当前账号与这些模型代码未打通；403 无法区分尚未上架与账号无权限，不能推断所有 OPC 账号均不支持。没有把 HappyWan 自动映射到 OPC 的 Wan3 模型。

## 统一供应商配置

按用户要求，HappyWan 和 Wan3 统一读取 `provider`。当前 HappyWan 仅接入已验证的百炼；选择其他供应商时在上传和提交前明确报错，不隐式回退到百炼。后续 OPC 开通后需核验其 HappyWan 模型代码及请求协议，再增加对应适配。已提交任务的异步恢复继续使用原台账中的供应商。

节点接口、原 Wan3 百炼/OPC 映射和示例回归共 134 项通过。部署 220 时将有效配置中的 `provider` 设置为 `bailian`，因此后续 Wan3 与 HappyWan 新请求均使用百炼。

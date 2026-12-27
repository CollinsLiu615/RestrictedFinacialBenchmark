# rfb.models — 模型适配器与资源预算（T-005）

无第三方依赖（仅标准库 `urllib`），支持：

| provider | 说明 |
|---|---|
| `openai` / `openai_compatible` | `POST {base_url}/chat/completions`，兼容 DeepSeek、智谱、SiliconFlow 等 OpenAI 风格端点 |
| `anthropic` | `POST {base_url}/messages`（`x-api-key` + `anthropic-version`） |
| `mock` / `fake` | 离线确定性的 `FakeModel`，用于 smoke / 单测 / 无 key 演示 |

## 凭据与预算

- API key **只从环境变量读取**：模型配置里写 `api_key_env`（变量名），不写密钥。
  代码不会把 key 写入日志；错误消息中出现的 key 会被 `[REDACTED]`。
- 便捷加载：`score --key-file api-Key/Key.txt` 会调用 `rfb.models.keyfile`，按端点域名/模型标签
  把 token 注入对应环境变量（只返回变量名，从不打印或落盘 token）；已有环境变量优先，除非
  `override=True`。
- 调用、输入 token、输出 token、墙钟时间、成本都可由 `BudgetTracker` 约束；
  每次 HTTP 尝试（含重试）都计一次 `calls`。成本需要显式配置价格（示例见
  `configs/models.example.json` 的 `cost_per_1k_tokens`），未配置时为 `null`。
- 429/5xx/超时/网络错误按指数退避重试；401/403/400 等不重试。预算耗尽抛
  `BudgetExceeded`，不会静默继续。FastAPI 风格 `{"detail": ...}`（如 ECNU 的
  `model_concurrency_exceeded`）与 `{"error": ...}` 两种错误体都能解析出消息。
- `omit_temperature: true` 可在请求体中省略 `temperature`（SubQ API 只接受 1.0，
  其余取值会返回 400）。`display_name` / `backbone` 仅用于榜单与论文标注。
- 供应商未返回 usage 时，用字符数保守估算并标记 `usage.estimated=true`。

## 快速检查（不需要 key）

```bash
python -m rfb.models list
python -m rfb.models ping --name mock-momentum
python -m rfb.models ping --name deepseek-v4.1-flash   # 需 DEEPSEEK_API_KEY
```

`configs/models.json` 是扁平注册表（别名 → `base_url`/`model_id`/`api_key_env`/
`provider`/`extra`/`cost_per_1k_tokens`）；`configs/models.example.json` 是带注释的示例。
两者都可用。

## 在 runner 中使用

```python
from rfb.models import LLMClient, BudgetTracker, make_model

budget = BudgetTracker(max_calls=200, max_cost_usd=10.0)
client = LLMClient(endpoint, budget=budget)      # endpoint 即 rfb.registry.ModelEndpoint
text = client.chat("…", system="…", max_tokens=2048)
print(client.usage_snapshot())                   # tokens / calls / cost / budget

# 或直接从模型配置项构造（无状态、便于测试）
model = make_model("deepseek-v4.1-flash", cfg)
reply = model.complete([{"role": "user", "content": "…"}])
```

`LLMClient.chat` 与 `rfb.agents.LLMClient.chat(user_prompt, system=…, temperature=…,
max_tokens=…)` 同签名，可替换使用。返回/记录字段：
`ModelReply(text, model, provider, usage, latency_ms, retries, request_id,
finish_reason, cost_usd)`。

## 验证

```bash
python3 -m unittest discover -s tests -p 'test_models.py' -v
```

测试用本机 mock HTTP server 覆盖：OpenAI 成功/usage/成本、500 重试、429 Retry-After、
401 不重试且不泄漏 key、重试耗尽；Anthropic system 分离、内容块拼接、529 重试；
预算上限、FakeModel 脚本、配置加载、CLI 与 runner 兼容层。**不访问外网。**

## 真实供应商验证（2026-12-27）

已用 `api-Key/Key.txt` 提供的三个 OpenAI 兼容端点完成真实调用（Qwen-4-35B-A3B / DeepSeek V4.1
Flash 1214 / SubQ Savant 1.5），覆盖 T1–T5；结果见 `docs/FINAL_EVAL.md` 与
`docs/paper/RFB_paper_final.md`。测试仍不访问外网（`tests/test_models.py`、
`tests/test_models_keyfile.py` 用本机 mock HTTP server）。

示例价格仅用于演示成本换算，不代表任何供应商的当前报价；请以官网价目表为准。

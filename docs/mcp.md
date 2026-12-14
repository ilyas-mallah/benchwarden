# MCP server (optional)

`pip install -e ".[mcp]"` adds an [MCP](https://modelcontextprotocol.io) server over the same functions, for one caller with
fixed spend limits. The caller name and the limits are set when the server starts, so a request cannot change them:

```
benchwarden mcp --caller alice --per-caller-usd 6 --max-job-usd 2 --workspace <name> --budget-confirmed
```

Tools: `plan_job`, `budget_status`, `run_gpu_job`, `run_bakeoff`, `run_ab`, `job_status`, `job_result`. A paid tool returns a
job id at once; the job runs in a thread of the server, and its Modal app stops when the server exits. Paid tools go through
the same ledger and card guard as the CLI.

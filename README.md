# rhand (`rh`)

A coding agent in Rust built on the [Freehand](https://github.com/microsoft/FreeHand) approach: one `bash` tool, a short prompt, a meter after every turn, and the model manages its own context. A few ideas come from [a0lite](https://github.com/agent0ai/a0lite).

Status: early development. The plan is in [PLAN.md](PLAN.md).

```
cargo build --release
rh "task"
```

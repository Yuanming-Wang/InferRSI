# C550 单方向调度实验

[验收单 #1527](https://github.com/InferMatrixLab/InferRSI/issues/1527) · [已确认的四臂设计](https://github.com/InferMatrixLab/InferRSI/issues/1527#issuecomment-7937046326)

仓外驱动使用独立 Git 版本。计划、旧证据、驱动和未来实测结果分别保留。当前阶段只请求无模型校准。任何旧数据回放或 CPU 检查都不构成新的设备测量。

## 无资源复核

准备 [试点 ZIP](https://github.com/user-attachments/files/36427388/metax-ucb-evidence.zip) 和 [验收正文附录](https://github.com/InferMatrixLab/InferRSI/issues/1527#offline-replay) 的 `review1527.py`。两份输入在运行前按 SHA-256 校验。使用干净检出、Git 和 Python 3.13，保留 LF。项目外提供两个输入文件。生成目录不可覆盖。

```sh
python -B prepare.py ../metax-ucb-evidence.zip ../review1527.py
python -B test_calibration.py ../metax-ucb-evidence.zip --cpu
```

第二步加 `--cpu` 时需要本机 CPU PyTorch。离线重放仅用原始设备记录，检查计时顺序、5 个用例的完整轨迹、20 对自比、停滞窗口、唯一指定候选与旧版 α 选择。命中位置、ε 和加速比不作为本轮的校准结果。

## 阶段一 · 单卡无模型校准

- 申请人自行租用并承担费用。单张独占 MetaX C550 64 GiB，Linux x86-64，驱动 3.100.1，MACA 3.10.2.6，Python 3.12.11，PyTorch 2.10.0+metax3.10.2.6。BF16，关闭 TF32，6 个 CPU 参考线程。租约从实际开始时计，含环境核对、测量、导出与清理，上限 7,200 秒，0 次模型请求。
- 设备与控制端应检出同一个完整提交，预置相同的 `inputs/`，无需传送历史原始请求。设备目录为 SSH 账号的 `~/c550-direction`，由控制端使用已核验主机身份的 SSH 别名和密钥认证。仅传经检查的编辑编号、种子、模式与提交号。每对测量分别开启新进程，临时目录用后清理，原始计时与验证记录回传控制端，记录归档后按租约释放设备。
- 在 #1527 核对 Dong 明确授权的范围、时间和提交后，由操作者传入授权评论链接和实际租约开始时间。链接仅用于审计，脚本不能代替人工确认。启动命令为 `python -B checkpoint.py --approval <校准授权评论链接> --lease-start <Unix秒> --ssh <已配置别名>`。没有批准不执行。设备释放须另核对租赁平台。
- 自比种子从 300000000 开始，步长 10000，前 20 个固定种子测 A/A，第 21 个测唯一指定候选。按第 19 项误差和 1% 下限重放历史。参考期、首个窗口 5–7、窗口前后代码任一变化，或五例验证失败、独立 final 降幅不足 30%、超时，均停审。校准不改 0.02 系数，另保留合成回放结果。
- 证据在 `out/plan/calibration/`。成功只得到 `AWAIT_REVIEW`。中断保留不完整记录及已知开销，不能重抽。正式比较须另得授权，不能由校准脚本启动。

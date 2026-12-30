# nlegs_v3 平地行走与抗推任务备份

训练主线在同级仓库原目录 `legs_rl_lab`，本地分支为 `lgy`。本备份存放原始 Python 包布局、V3 机器人、自定义驱动、任务和训练/回放入口，保留上游导入名 `legs_rl_lab`。上游为 `katazen/legs_rl_lab`，本人的 fork 为 `T1Amoo/legs_rl_lab`，2026-12-07 两者的 master 均为 `812abdfb5c890f626c1ef562bb5ce286b6fe1f95`。本地训练分支 `lgy` 直接从该提交建立。备份目录内的 Git 属性用于保留 USD 原始二进制。

## 新旧基线

旧行走策略取 V17 从 57200 继续训练、航向增益 0.8 的实际运行配置。旧低速策略取 V16 从 117400 开始的最后一条线。本轮主线只使用 Gym ID `nlegs_body_flat_v3_push`。

| 项目 | nlegs_v3 平地抗推 | 旧 W1196 |
|---|---|---|
| 机器人 | 整机模型 10.7292 kg，电池暂估 1.320 kg。J6 换 M01，轴移至 J5 下方 18 mm，范围 ±30°。单侧 Link_6 增至 0.7539 kg，足板约 210 × 92 mm。 | 对照 v2 CAD 为 10.8311 kg，J6 为 M02，轴在 J5 下方 50 mm，范围 ±0.35 rad，单侧 Link_6 为 0.3000 kg。 |
| 执行器 | 场景加载任务内覆盖的 DelayedDCMotor。全 12 轴 Kp/Kd 300/5，名义力矩平台 26 Nm，曲线截距 55 Nm，模型空载速度 5.5 rad/s，仿真速度上限 6.5 rad/s。启动时再随机化平台、速度、摩擦、惯量、PD。 | V17 采用旧机 PACE 拟合及测功机曲线，同号左右关节共享名义模型。J1–5 标称 300/5、26 Nm，J6 为 50/1、5.8 Nm。 |
| 延迟与零偏 | 一组驱动包含 12 轴，按环境在 reset 抽一个 2–6 子步延迟，即 4、6、8、10、12 ms。同一环境内 12 轴共用。编码器零偏覆盖 J2/J6 ±0.015 rad、J5 ±0.04 rad，关节速度观测低通时间常数 12–20 ms。 | V17 逐轴叠加 0–20 ms 整数延迟，并有左右踝 10 ms 差值互换的配对样本。该线的编码器零偏仅 J6 ±1°。 |
| 仿真与命令 | 纯平地，物理步长 2 ms、策略 50 Hz。前后 −0.30～+0.50、横移 ±0.30 m/s、偏航 ±1 rad/s，4–6 s 重采样，关闭 heading_command。普通任务配置 45% 站立抽样，20% 纯纵向、12% 纯横移、12% 纯转向，其余混合。 | V17 物理步长 1 ms、策略 50 Hz，横移 ±0.25 m/s，纵向及偏航范围同新任务，10 s 重采样，22% 站立抽样，启用航向命令并另设直线专项样本。V16 物理步长 5 ms，前后 −0.20～+0.30、横移 ±0.20 m/s、偏航 ±0.50 rad/s。 |
| 相位与行走 | 运动用 0.6 s 周期、55% 支撑比；命令向量范数 ≤0.1 时清零，学生相位归零。纯前进 0.05 m/s 会落入站立区。运动摆脚目标 3.6 cm，考虑足底点最低高度。 | V17 同周期，但零命令也持续踏步。V17 有 3.5 cm 中摆期净空、跨周期偏航和直行足向奖励，侧移专项按足底间隙考核。V16 把相位通道置零，靠迈步和落地奖励引导。 |
| 推拉与恢复 | 静站外力分 6 级，55% 短推拉、45% 持续推拉；另有 22% 零速失衡重置。行走时每 5–8 s 注入水平速度扰动。恢复中用质心位置和速度算捕获点，与足底支撑范围比较，放松默认站姿约束，按接触状态引导换脚。撤力后的参考补步预算最多 3 步、0.80 s。 | V17 侧重有命令时的步态、左右对称及航向，使用通用推扰。V16 重点是低速、静止和主动出脚；最终一条线对慢前进、后退、侧移、转向另算落脚换重。 |
| 奖励与优化 | 线速度/偏航跟踪权重 3.0/1.5，静站默认位/平衡 +2/+1.5，恢复捕获点 −16、接触与净空各 +2、恢复成功事件 +125、失败终止 −250。强推或补步期间，零命令的线速度跟踪权重置零，轻推缩至 0.40，撤力宽限期缩至 0.15。PPO 有镜像增强和镜像损失，系数 4。 | V17 线速度/偏航跟踪权重为 1/1，纵向和横向按不同核宽处理。相同名称的权重需结合核函数和生效阶段比较。 |

表中权重是配置系数。标准 Isaac Lab 奖励管理器按 0.02 s 控制步长累计，恢复成功的 +125 对应触发当步 +2.5。站立比例是采样设置，最终零命令帧比例还会受命令死区影响。源码与旧基线可分别查阅[机器人几何](source/legs_rl_lab/legs_rl_lab/assets/nlegs_v3/README.md)、[任务配置](source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task/task/flat_v3_push/body_env_cfg.py)、[恢复奖励](source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task/task/flat_v3_push/mdp/rewards.py)、[旧 V17 运行配置](../../reports/w1196_old_motor_closeout_20261207/cloud_retained/V17/20261203_gain08_from57200/params/env.yaml)及[旧 V16 运行配置](../../logs/rsl_rl/w1196_v16_lowspeed/20261207_103408_directional_from117400_2048_seed42/params/env.yaml)。

## 训练、蒸馏和部署入口

- **普通任务**使用 705 维 actor（47 × 15），输出 12 轴默认角偏移，动作缩放 0.25。Critic 为 1005 维，含外力等特权信号。普通任务可以单独配置 PPO；仅选择这个 ID 不会自动执行蒸馏。默认环境数 4096、每轮 24 步、4000 轮、每 200 轮保存。脚本中的 run_name 含 teacher1，实际角色由任务 ID 决定。[注册](source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task/task/flat_v3_push/__init__.py) · [训练入口](scripts/rsl_rl/train.py)
- **教师任务**为 `nlegs_body_flat_v3_push_teacher`。实际配置仍选用普通 PolicyCfg；TeacherPolicyCfg 定义了延迟外力项，但未绑定到 policy。教师额外看到受扰时的补步相位，站立抽样为 70%。本机也对教师任务执行了 reset 和一次零动作 step，实际 actor 705 维、critic 1005 维；按注释提供 780 输入的教师权重会有维度不匹配风险。**蒸馏脚本**另将教师环境站立抽样改为 55%，学生抹除每帧零命令的补步相位；可另外提供 V2 行走专家。生成的学生由一个 actor 部署。[蒸馏入口](source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task/task/flat_v3_push/distill_student.py)
- **回放与实机**。本分支 MuJoCo 脚本直接选择 V3 XML。上游主线的 `deploy/rl_real_py/configs/common.yaml` 指向 `2026-12-02_w1196_flat_v3_push_student1`；该提交未携带对应模型。部署的横移上限为 ±0.14 m/s，零命令相位渐弱 0.5 s，两者都与训练命令处理有差异。仓库的 `milestones/v3.2-push-human4.md` 记录的是 V2 抗推实验。[V3 仿真入口](source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task/task/flat_v3_push/sim2sim_body.py)

## 本机验证与运行边界

在 `biped` 环境将当前工作目录的 `source/legs_rl_lab` 加入 PYTHONPATH，即可显式选择本份源码。训练主线与备份分别验证普通任务的两个并行环境 reset 和一次零动作 step；actor/critic 形状为 (2,705)/(2,1005)。MuJoCo 编译通过，USD 有 12 个转动关节；URDF 与 MJCF 的总质量均为 10.729238 kg。这些检查未加载策略或更新权重。

当前 `biped` 的 rsl-rl-lib 为 3.1.2。其 runner 要求旧式 policy 字段，配置校验报告缺少 policy；上游使用拆分的 actor/critic，蒸馏和导出还导入本环境缺少的 rsl_rl.models.MLPModel。开始正式训练前需要配套的 runner 与 Isaac Lab RL 接口。本次保留上游训练代码原样，未升级已有环境。

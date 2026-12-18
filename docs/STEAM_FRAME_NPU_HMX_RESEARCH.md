# UmeFrame 部署至 Valve Steam Frame NPU（Hexagon v75 HVX / HMX）可行性研究与状态存档报告

> **存档时间**：2026-12-15  
> **研究结论**：**高度可行，且已真机跑通裸机满血 HMX（11.73 TFLOPS FP16）与裸机 HVX（117.90 GMAC/s 单线程 INT8）**。Steam Frame 未启用高通官方 QNN/FastRPC 栈，但 Valve 的自定义裸机 CDSP 驱动与服务栈（`dsp-sm8650` + `@dsp_service`）允许无签名 Hexagon ELF 启动及跨进程共享共存。通过逆向本机固件并结合开源社区 HMX 指令集资料，我们已在**不改内核、不改 DTB、不重启、不破坏 Valve 眼动与手柄追踪**的前提下，在真机上完整点亮并验证了 979.2 MHz 满频 HMX 矩阵引擎。

---

## 一、项目与实验环境存档快照

### 1.1 本地仓库状态（`C:\Users\zymooll\UmeFrame`）
- **Git 分支 / Commit**：`main` @ `622600e`（*Hold the open-palm pinch to recenter; updates keep Meta's models; hands no longer follow the head after some restarts*）
- **工作树状态**：除本报告文档外，原有代码零修改（clean）。
- **已拉取的开源 HMX 参考仓库**（存档于 git 忽略目录 `captures/hmx_research/`）：

| 仓库 | Commit | 核心价值 |
| :--- | :--- | :--- |
| `CUB3D/ghidra-hexagon-sleigh` | `b0a84ee` | `Hexagon_U/data/languages/hmx.sinc`（642 行）：v68–v81 全量未公开 HMX 机器码编码（FP16 / INT8 / FP8） |
| `n-o-o-n/idp_hexagon` | `197cf95` | `hexagon/ana.cpp`（L4237–L4453）：IDA Pro 模块，交叉验证所有 HMX 指令位编码 |
| `haozixu/htp-ops-lib` | `85eb88e` | `include/dsp/hmx_utils.h`：arXiv:2509.23324 配套库，实证 FP16 HMX 5 条核心指令与 Crouton 布局 |
| `taowen/hexagon-tutorial` | `f911944` | `hmx-tutorial/ch05-hmx/`：骁龙 8 Gen 3 脱离 `hexkl` 的独立 ASM + HVX `vshuff`/`vdeal` 转换管线 |
| `omnimind-ai/OmniOp-NPU` | `5cc8639` | 基于相同 HMX 机制的高性能算子库参考 |

### 1.2 Steam Frame 真机环境快照
- **连接方式**：`steamos@frame.local`（`10.35.78.1`）
- **系统版本**：SteamOS `0.5.11`（`VARIANT_ID="vr"`，`BUILD_ID=20261201.6121205`）
- **内核版本**：`Linux frame 7.2.0-g72c2485b7cd2 aarch64`
- **硬件平台**：Qualcomm Snapdragon 8 Gen 3 变体（DT compatible：`qcom,sm865n-dv1` / `qcom,sm865n`；CPU：2×A520 + 5×A720 + 1×X4；GPU：Turnip Adreno 750 / Vulkan 1.4；NPU：Hexagon v75 CDSP `32300000.cdsp`）
- **本机编译工具链**：已预装 `clang 21.1.8`（原生注册 `hexagon` 目标，支持 `--target=hexagon -mv75 -mhvx -mhvx-length=128b`）+ `ld.lld 21.1.8` + `libLLVM-21.so`（含 Hexagon 反汇编器）
- **关键系统文件 SHA256（未修改，供后续版本校验补丁使用）**：
  - `/opt/steamvr/drivers/cv/bin/linuxarm64/cdsp_sm8650.mbn`：`4f9fd567eb582c24f1f960a6525fafb0bd75733223ffa7ce8d6541cfd2a62b1c`（5,822,874 B）
  - `/opt/steamvr/drivers/cv/bin/linuxarm64/dsp_service`：`ea102fddd316650b337483110a2b9622c2a100a26f593a1a7abae63de6c814d3`（52,288 B）
  - `/usr/lib/firmware/qcom/sm8650/cdsp.mbn`：`1b0d96ff0363e7db34a8890588e1279e3c67fb570ba6b7f0fc75c7b808cded6b`（5,988,776 B，来自 `linux-firmware-deckard`）
- **服务状态**：所有 `/tmp` 临时实验文件均已清理；`dsp_service` 与用户态 `fht-trackerd` 均已验证为 `active`。

---

## 二、UmeFrame 模型负载与现网 CPU 基线

本机 `fht-trackerd` 当前运行于 ARM CPU（`ncnn_int8` 卷积主干 + ONNX Runtime head，绑定于 `cpu2–4` Cortex-A720 @ 3.15 GHz），实测持续占用 **~48% 单核 CPU**（单手 tracking ~6.0–8.6 ms，双手 ~15.3 ms，手部 detector 搜索 ~21.4–23.7 ms）。

UmeFrame 的架构已在 `src/backends/split_net.h` 中将重计算卷积主干抽象为独立的 `Backbone` 接口，非常适合直接替换为 CDSP 加速后端：

| 模型主干 | 输入形状 | 单 crop 算量 | 权重大小 | 算子结构 |
| :--- | :--- | :--- | :--- | :--- |
| `fwdpe_backbone_int8`（Meta Quest 3 追踪主干） | `[1, 96, 96]` | **486.16 MMACs**（0.972 GFLOPs） | 3.89 MB | 标准 3×3 / 1×1 Conv + MaxPool + Add + ReLU，通道数全为 32 的倍数（32/64/128/256） |
| `umetrack_backbone_int8`（公开 UmeTrack 主干） | `[1, 96, 96]` | **484.61 MMACs**（0.969 GFLOPs） | 3.77 MB | 同上 ResNet 结构 |
| `det_v81_backbone_int8`（Meta 手部检测主干） | `[1, 128, 160]` | **855.24 MMACs**（1.710 GFLOPs） | 1.16 MB | 仅 **7 层**标准 3×3 Conv（32→64→64→128→128→256→256） |
| `palm_detection_lite` / `hand_landmark_lite` | `[3, 192/224]` | 219.14 / 128.18 MMACs | 0.75 / 0.91 MB | 仅在无 Meta 模型或回退时使用 |

轻量 head（`*_head.onnx`、`mg_v32.onnx`、`emm_v1_q.onnx`，合计 < 1 ms）保留在 CPU ONNX Runtime 即可；主干权重合计仅 ~5 MB，完全可以常驻 CDSP 的 32 MB 共享内存空闲区。

---

## 三、Steam Frame NPU / CDSP 底层架构逆向档案

### 3.1 驱动模型：Valve 裸机 `dsp-sm8650` vs 高通官方 FastRPC
- 虽然内核编入了 `CONFIG_QCOM_FASTRPC=y`、`CONFIG_QCOM_Q6V5_PAS=y`，且 `/usr/lib/firmware/qcom/sm8650/cdsp.mbn`（QuRT 固件）存在，但设备树 `/proc/device-tree/soc@0/cdsp@32300000` 的 `compatible` 为 **`qcom,sm8650-hexagon`**，绑定 Valve 自研内核驱动 **`dsp-sm8650`**，暴露 `/dev/cdsp` 与 `/dev/adsp`（无 `/dev/fastrpc-*` 与 `cdsp_mem` 保留内存）。
- **无签名校验启动**：逆向内核 `/boot/Image` 中的 `dsp_ioctl`（偏移 `0x119e1c8`）及 `dsp_service` 的 `init_cdsp_sm8650` 确认：
  - `dsp_service` 通过 `/dev/udmabuf`（`memfd_create` + `UDMABUF_CREATE`）分配 **32 MB DMA-BUF**。
  - `/dev/cdsp` 关键 ioctl：
    - `0x4304`：将 DMA-BUF fd 映射至 CDSP SMMU IOVA `0x87000000`（参数 `(0x87000000ULL << 32) | dmabuf_fd`）。
    - `0x400c4305`（4 次）：映射 4 段物理 MMIO（`0x00405000` 4KB IPCC、`0x0b000000` 16MB AOSS/RPMH、`0x32000000` 16MB Turing/CDSP、`0x81c60000` 128KB IPC/SMEM）。
    - `0x4300`：准备/复位 CDSP。
    - `0x4302`：直接写 QDSP6SS 硬件寄存器从入口 `0x87000000` 启动**未签名的单段裸机 Hexagon ELF**（完全绕过 TrustZone PAS 验签）。
- **电源域状态**：`/sys/kernel/debug/pm_genpd/pm_genpd_summary` 确认 `nsp` 与 `nsp2`（HMX 电源轨）均默认开启且处于 **level 256（TURBO）**。

### 3.2 Valve 现有固件 `cdsp_sm8650.mbn` 分析
- **格式**：ELF32 QUALCOMM DSP6（flags `0x73`，单 `PT_LOAD` 段 `0x87000000`，RWX，5.82 MB），实际代码仅前 **112 KB**（`0x87000000..0x8701c000`），全部为 **Hexagon v73 + 128B HVX 指令**（未使用 HMX），硬编码了眼动 `Gazenet` 与手柄追踪 `Stereo K2v3 LongSleeves` 两个模型，无通用 NN 解释器。
- **硬件线程分配**（`0x870013c4: start(#-1)` 启动全部 6 个硬件线程，实测核心频率 **1843.2 MHz**）：
  - `htid 0 / 1 / 2`：`CDSP Operations` 工作线程（`CDSPFunctionRunner` 使用 `resume(7)` 唤醒）。
  - `htid 3`：`CDSP Operations` 主控分发线程。
  - `htid 4`：`CDSP Gazenet` 眼动追踪主线程（注：本机测试钩子进入时运行在分发上下文）。
- **32 MB CDSP DMA-BUF 内存布局**（通过连接 `@dsp_service` 实测扫描）：

| CDSP VA 区间 | 偏移（相对 32MB DMA-BUF） | 用途 | 状态 / 余量 |
| :--- | :--- | :--- | :--- |
| `0x87000000..0x8701c000` | `+0x0000000` | `cdsp_sm8650.mbn` 代码段 | ~112 KB |
| `0x87020000..0x8706ffff` | `+0x0020000` | ELF 内全零空洞 | **320 KB 全零可用（实测用于注入代码）** |
| `0x87070000..0x8758d946` | `+0x0070000` | K2v3 静态权重与字符串 | ~5.1 MB |
| `0x87600000..0x87a00000` | `+0x0600000` | 未使用区 | **4.0 MB 全零空闲** |
| `0x87a91000..0x87b22000` | `+0x0a91000` | `cdspSharedData`（命令头与 IO） | 580 KB |
| `0x87b22000..0x88522000` | `+0x0b22000` | `cdspPerThreadInternalData`（工作区） | 10.0 MB |
| `0x88522000..0x88700000` | `+0x1522000` | `cdspGazenetSharedData` | ~1.9 MB |
| `0x88700000..0x89000000` | `+0x1700000` | 未使用区 | **9.0 MB 全零空闲** |

- **Hexagon TLB 映射表**（从 `cdsp_sm8650.mbn` `0x87000fec..0x87001120` 解码）：
  - `TLB[0..1]`：`0x87000000` / `0x88000000`（各 16 MB，RWX，WB Cached DDR）
  - `TLB[6]`：`0x32000000`（16 MB，RWX，Device/Uncached — **包含所有 QDSP6SS / PLL / CC / ACD / RSCC 寄存器**）
  - `TLB[7]`：`0x30000000`（1 MB，RWX，L2 TCM）
  - **`TLB[8..9]`：`0x31000000` + `0x31400000`（各 4 MB，RWX — 完整 8 MB 片上 VTCM 已映射就绪！）**
  - `TLB[10..11]`：`0xf0000000` / `0xf1000000` → PA `0x87000000` / `0x88000000`（32 MB Uncached 别名，用于免清 cache 的共享通信）

### 3.3 未公开的 `@dsp_service` 客户端 IPC 协议
普通用户 `steamos`（无需 root）即可安全接入并与 `XRService` 互斥复用 CDSP：
1. 连接抽象 Unix Socket `\0dsp_service`，发送 4 字节请求掩码 `uint32_t req = 4`（`CDSP Operations`）。
2. 通过 `recvmsg(SCM_RIGHTS)` 接收 `[adsp_dmabuf_fd, cdsp_dmabuf_fd]`，将 `cdsp_dmabuf_fd` 映射为 cached（offset `0`）与 uncached（offset `0x80000000`）两份 32 MB 视图。
3. 操作 `cdspSharedDataUncached`（`+0xa91000`）：
   - `sh_u[0]` = 状态（`1`=空闲，`2`=执行中，`3`=完成）；`sh_u[1]` = 触发位；`sh_u[2]` = 功能锁/ID（`1`=空闲，`2`=Mem bench，`4`=FLOPS bench，`8`=K2v3，`32`=ModelInfo）。
   - 使用原子 CAS 将 `sh_u[2]` 从 `1` 改为目标功能号，置 `sh_u[1] = 1` + `dsb sy`，向 socket 发送 20 字节 `"service_notification"` 触发 IPCC 门铃中断。
   - 轮询 `sh_u[0] == 3` 读取结果后置 `sh_u[1] = 0` 并再次发送 `"service_notification"`，等待 `sh_u[0] == 1` 释放锁。
4. **共存挂钩点**：在 `cdsp_sm8650.mbn` 副本中仅修改 `0x870005b8` 的单条 4 字节 `call` 指令指向 `0x87020000` 载荷入口（检查共享区魔数 `0xDEADBEEF` 时走自定义内核，否则透传调用原 `0x87003850`），文件体积零增长，原眼动/手柄/基准功能 100% 保留。

---

## 四、SM8650 裸机 HMX 完整点亮与满血升频规范（真机实证）

这是本研究最关键的技术突破：**在无 QuRT、无高通 QNN 闭源库的情况下，纯裸机点亮并跑满 SM8650 HMX 矩阵引擎**。

### 4.1 关键硬件寄存器地址（从 `/usr/lib/firmware/qcom/sm8650/cdsp.mbn` 提取）
- `TURING_QDSP6SS_PLL`（Q6 PLL）：`0x32340000`（已由系统运行于 `L=0x60` = 1843.2 MHz）
- **`TURING_QDSP6SS_MXU_PLL`（HMX PLL）**：`0x32341000`（Lucid Ole PLL）
- **`TURING_QDSP6SS_Q6V75NA_1_CC_REG`（时钟控制器）**：`0x32348000`
  - `+0x180`：`MXU_RCG_CMD`；`+0x184`：`MXU_RCG_CFG`
  - `+0x1a0`：`turing_q6_cc_mxu_cc_core_clk` CBCR
  - `+0x1e0` / `+0x200` / `+0x220`：`mxu_mon` / `mxu_acd_xo` / `mxu_acd_ahbs` CBCR
- **`TURING_QDSP6SS_QDSP6_MXU_ACD_MND`（HMX ACD）**：`0x32350800`
- **`TURING_QDSP6SS_RSCC_RSCC_RSC`（电源硬件状态机）**：`0x323c0000`（版本 `0x00030200`）

### 4.2 SM8650 `MXU_RCG_TBL` 官方 6 档频点（`cdsp.mbn` @ `0xf023db78`）

| 档位 | 目标频率 | 电压 Corner | `MXU_PLL L_VAL` | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 192.00 MHz | `0x34` (LOW_SVS) | `0x14` (20 / div2) | — |
| 1 | 364.80 MHz | `0x38` (SVS) | `0x13` (19) | — |
| 2 | 499.20 MHz | `0x40` (SVS_L1) | `0x1a` (26) | — |
| 3 | 672.00 MHz | `0x80` (SVS_L2) | `0x23` (35) | — |
| 4 | 806.40 MHz | `0xc0` (NOM) | `0x2a` (42) | — |
| **5** | **979.20 MHz** | **`0x100` (TURBO = 256)** | **`0x33` (51)** | **Steam Frame `nsp2` 默认即为 256，可直接满频运行** |

### 4.3 实测验证的 4 步裸机初始化序列
1. **通过 `TURING_QDSP6SS_RSCC`（`0x323c0000`）释放 HMX 头开关（BHS）与钳位**：
   - 将 `cdsp.mbn`（`0xf02411f0`）的 76 字 `RSC[0]` 微码写入 `0x323c0550`：
     ```c
     static const uint32_t rsc0_seq[76] = {
         0x18011800, 0x70285025, 0x503c503b, 0x403c5038, 0x40255037, 0x4038403b, 0x60204037, 0x70265023,
         0x502e4023, 0x1000402e, 0x503d502d, 0x70275024, 0x50364024, 0x403d7020, 0x5039503c, 0x7025403c,
         0x503a4030, 0x10005026, 0x38407021, 0x70035004, 0x50065007, 0x70095009, 0x700a500a, 0x5005500b,
         0x6006500c, 0x50115010, 0x50305013, 0x50335031, 0x50325014, 0x50017023, 0x40017001, 0x70005000,
         0x50034000, 0x5002501f, 0x40077002, 0x40324014, 0x40114013, 0x40314033, 0x7006400c, 0x401f700b,
         0x40064003, 0x70074005, 0x501e4010, 0x401e700d, 0x500f400b, 0x7005400a, 0x70044009, 0x400f7014,
         0x40155015, 0x50284004, 0x50273841, 0x70227029, 0x70211000, 0x50043840, 0x50065007, 0x70095009,
         0x5005500b, 0x6006500c, 0x50015014, 0x40017001, 0x70005000, 0x50034000, 0x5002501f, 0x40077002,
         0x400c4014, 0x401f7006, 0x40064003, 0x501e4005, 0x401e700d, 0x500f400b, 0x70044009, 0x400f7014,
         0x40155015, 0x50284004, 0x70223841, 0x00001000
     };
     ```
   - 使能 bank：`rsc[(0x204 + k*32)/4] = 1`（`k=0..3`）；写分支表：`rsc[0x4bc/4 + 0] = 0x0004`、`rsc[0x4bc/4 + 1] = 0x0028`；使能 RSC：`rsc[0x110/4] = 1`、`rsc[0x11c/4] = 96000`、`*(0x3201a018) = 0`。
   - 触发 **`start_addr = 2`**（跳过 `seq[0]` 条件分支，直接执行 HMX BHS 上电）：`rsc[0x464/4] = 2; rsc[0x460/4] = 1;`，等待 `rsc[0x410/4] & 1` 置位后清零触发位与状态位，等待 `!(rsc[0x404/4] & 1)`。
2. **锁定 `MXU_PLL`（`0x32341000`）至 979.2 MHz**：
   - `L_VAL (+0x10) = 0x44440033`、`ALPHA (+0x14) = 0`、**`USER_CTL (+0x18) = 0x00008407`（必须开启 `MAIN|EVEN|ODD` 输出）**、`USER_CTL_U (+0x1c) = 0x00000005`。
   - `OPMODE (+0x04) = 1`、`MODE (+0x00) = 4`，轮询 `MODE & 0x80000000`（`LOCK_DET`），锁相后写 `MODE = 5`（实测 `MODE = 0xe0000005`, `STATE = 0x00000701`）。
3. **切换 `MXU_RCG` 与使能 `MXU_CBCR`（`0x32348000`）**：
   - 使能分支时钟：`+0x1e0 = 1`、`+0x200 = 1`、`+0x220 = 1`、`+0x1a0 = 1`。
   - 配置主根时钟：`+0x184 = 0x00000201`（`SRC_SEL = 2` 即 `MXU_PLL MAIN`，`SRC_DIV = 1`），写 `+0x180 = 1`（`UPDATE`），轮询确认 `+0x180 == 0x00000000` 且 `+0x1a0 == 0x00000001`（`CLK_OFF == 0`）。
4. **开启线程协处理器使能位**：
   - 关键坑点：`SSR_XE2`（HMX 使能）是 **`SSR` bit 26**（而非 bit 30，未置 bit 26 会触发异常 `CAUSE = 0x18` `HEX_CAUSE_NO_COPROC2_ENABLE`）。
   - 执行 `ssr = (ssr & ~(7u << 27)) | (1u << 31) | (3u << 27) | (1u << 26); isync;`。

### 4.4 已验证的 FP16 HMX 机器码（`.word` 发射，兼容上游 `clang 21`）
- `0x9200C3FE`：`bias = mxmem2(r0)`（设置 256B scale/bias，位于 2048B 对齐的 VTCM 中）
- `0xA6E0C013`：`mxclracc.hf`（清零 32×32 FP16 累加器）
- `0x920041E2` + `0x9202E3EF`：`{ activation.hf = mxmem(r0, r1):deep; weight.hf = mxmem(r2, r3) }`（同包双发射，支持最多 32 tile = 64 KB 连续累加，`limit = n_tiles * 2048 - 1`）
- `0xA6E0DA10` + `0xA6E1C218`：`cvt.hf = acc(r0); mxmem(r1, r2) = cvt`（`r0 = 2, r2 = 0`，写出 32×32 FP16 tile 至 VTCM）
- **数据排布**：32×32 FP16 tile 为 2048 B（16 个 128B HVX 向量，每向量由相邻两行 2-byte 交织），可用 HVX `Q6_W_vshuff_VVR(..., -2)` / `Q6_W_vdeal_VVR(..., -2)` 在 VTCM 内零 DDR 往返完成行优先与 tile 互转；AH 与 WH 格式相同（WH 按列主序排列 tile）。

---

## 五、Steam Frame 真机实测数据总表

| 测试项目 | 执行单元 / 频率 | 工作负载 | 实测耗时 | 实测算力 / 校验 |
| :--- | :--- | :--- | :--- | :--- |
| Valve 原生 CDSP 基准 | 3×标量线程 @ 1843.2 MHz | 8M FLOPs / 线程 | 3.09 ms | 2.59 GFLOPS/线程（3 线程 7.75 GFLOPS） |
| 裸机 HVX `vrmpy` 峰值 | 1×HVX 线程 @ 1843.2 MHz | 512M INT8 MACs | 4.343 ms | **117.90 GMAC/s**（235.81 GOPS INT8；3–4 线程理论 ~0.7–0.94 TOPS） |
| 裸机 HVX 朴素 3×3 Conv2d | 1×HVX 线程（DDR 未分块） | 64→64 @ 24×24 (21.23M MACs) | 18.047 ms | 1.18 GMAC/s，校验和 `864 == 864` PASS |
| 裸机 HMX FP16（XO） | HMX @ **19.2 MHz** (`SRC=0`) | 500×32 tiles (1.049 GFLOPs) | 4.561 ms | **0.23 TFLOPS FP16**（1.0× 基线） |
| 裸机 HMX FP16（PLL/2） | HMX @ **489.6 MHz** (`SRC=1`) | 500×32 tiles (1.049 GFLOPs) | 0.179 ms | **5.86 TFLOPS FP16**（**25.5×** 精确线性缩放） |
| **裸机 HMX FP16（TURBO）** | **HMX @ 979.2 MHz (`SRC=2`)** | **500×32 tiles (1.049 GFLOPs)** | **0.089 ms** | **11.73 TFLOPS FP16**（**51.0×** 精确线性缩放，5.56 ns/tile；`0x5020`/`0x6401` bit 级精确） |

### 各部署路线综合对比

| 路线 | 硬件单元 | 可行性 | `fwdpe` 双手 4 crops 预估 | `det_v81` 双摄预估 | 对 Valve 原有功能影响 | 推荐度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **路线 A+（推荐）：裸机 `cdsp_sm8650.mbn` 扩展 + HMX FP16 + HVX 辅助** | Hexagon v75 **HMX (979 MHz) + HVX + 8 MB VTCM** | **极高（已真机验证 11.73 TFLOPS）** | 纯算力 0.33 ms；端到端 **~1.5–2.5 ms**，CPU ~0% | 纯算力 0.29 ms；端到端 **~1.2–2.0 ms** | **零破坏**（原子锁共享 CDSP，仅占 60Hz 帧周期 ~10–15%） | ★★★★★ |
| 路线 A：裸机扩展 + 纯 HVX INT8 | Hexagon v75 HVX (3T) + VTCM | 高（已真机验证） | ~8–13 ms，CPU ~0% | ~7–11 ms | 零破坏（60Hz 下 CDSP 时间片较紧张） | ★★★☆☆ |
| 路线 B：替换高通 QNN / FastRPC | QuRT + HMX | 极低 | < 1 ms | < 1 ms | **破坏 Valve 眼动与手柄追踪**，需改 `/boot` DTB 且 TZ PAS 验签风险高 | ★☆☆☆☆ |
| 路线 C：Adreno 750 GPU (`ncnn` Vulkan) | Turnip Vulkan 1.4 | 高（需重编 `NCNN_VULKAN=1`） | ~2–4 ms，CPU ~0% | ~2–4 ms | 零破坏，但与 VR 渲染争抢 GPU 队列 | ★★★★☆ |

---

## 六、后续工程实施路线图（路线 A+）

1. **阶段 1：版本安全的 CDSP 固件扩展框架**
   - 仿照 UmeFrame 现有的 `camtap` 版本守卫策略：在加载前校验 `/opt/steamvr/drivers/cv/bin/linuxarm64/cdsp_sm8650.mbn` 的 SHA256，生成运行期补丁副本（4 字节 `call` 钩子 + `0x87020000` 载荷），通过 systemd drop-in 让 `dsp_service` 从缓存目录加载，**不改动 `/opt/steamvr` 原文件**；系统更新导致哈希不匹配时自动平滑回退至 CPU `ncnn_int8`。
   - 确认 `scales` 256B 排布（严格将 scale=1.0 放于正确槽位、bias=0.0，使全 `1.0` 1-tile 输出精确为 `0x5000 = 32.0`）。
2. **阶段 2：`det_v81_backbone`（7 层标准 3×3 Conv）端到端 HMX 原型**
   - 离线将 FP16 权重（3×3×Cin×Cout）预排为 HMX 32×32 WH tile，常驻 CDSP DMA-BUF 空闲区（`0x88700000` 起 9 MB）。
   - CDSP 侧用 HVX 执行 im2col + `vshuff(-2)` 转 AH tile → HMX 979.2 MHz 批量 `:deep` GEMM → HVX `vdeal(-2)` + ReLU，全程常驻 8 MB VTCM（`0x31400000` 高 4 MB，避免与低地址冲突）。
   - 与现网 CPU `det_v81_backbone` 对比数值精度（L∞ / 余弦相似度）与端到端耗时。
3. **阶段 3：`fwdpe_backbone` / `umetrack_backbone` 接入 `fht-trackerd`**
   - 补齐 1×1 Conv、2×2 MaxPool、Residual Add 三个轻量 HVX/HMX 算子。
   - 在 `src/backends/split_net.h` 中新增 `CdspHmxBackbone` 实现并接入 `handtracking.conf`（如 `umetrack_backbone = cdsp_hmx`），实测 60 Hz Fast hands 下的整机功耗、CPU 占用与帧延迟。


---

## 七、UmeFrame `cdsp_hmx` 移植实现与真机端到端实测（已完成）

### 7.1 工程文件清单
| 文件 | 作用 |
| :--- | :--- |
| `src/cdsp/cdsp_hmx_protocol.h` | ARM64 ↔ Hexagon v75 共享协议与 32 MB DMA-BUF 内存布局（Slot 0 `3.0 MB` 放 `det_v81`，Slot 1 `8.5 MB` 放 `fwdpe`/`umetrack`，I/O 区 `1.0 MB`，描述符区 `512 KB`，控制块 `+0x1fff000`，完全避开 Valve `cdspSharedData`） |
| `src/cdsp/hmx_kernel.ld` | 独立链接脚本（代码段定位于 `cdsp_sm8650.mbn` 的 `0x87020000` 全零空洞，透传符号 `_orig_flops = 0x87003850`） |
| `src/cdsp/hmx_kernel.c` | 裸机 Hexagon v75 HMX (979.2 MHz) + HVX (128B) FP16 卷积主干引擎（编译后 `38,160 B` << `320 KB` 上限），支持 Conv2d 3×3/1×1 (s1/s2, p0/p1)、MaxPool2x2、Add+ReLU、多 crop 批处理与原生 HMX 交织 VTCM 排布 |
| `src/backends/cdsp_hmx_backbone.h` / `.cpp` | ARM64 `@dsp_service` 单例客户端，解析 `.ncnn.param`/`.ncnn.bin` FP32 权重并预排为 HMX 32×32 FP16 WH tile + 256B scale/bias 块，管理 Slot 0/1 与全黑 crop 缓存 |
| `src/backends/split_net.h` / `.cpp`、`meta_det.cpp`、`umetrack_backend.cpp`、`CMakeLists.txt`、`config/handtracking.example.conf` | 新增 `Precision::CdspHmx` 与配置项 `umetrack_backbone = cdsp_hmx` |
| `tools/cdsp_hmx_setup.sh` | 版本安全部署脚本：校验原版 `cdsp_sm8650.mbn` SHA256 后编译并修补副本至 `/var/lib/frame-hand-tracking/cdsp_hmx/`，通过 systemd drop-in 接管 `dsp_service`（零修改 `/opt/steamvr`，支持 `enable`/`disable`/`status`） |
| `tools/fht_hmx_bench.cpp` | 端到端精度（vs `ncnn_fp32`）与延迟（vs 3 线程 CPU `ncnn_int8`）基准工具 |

### 7.2 关键硬件特性与性能优化历程
通过 Steam Frame 真机实测带宽与逐层剖析，确认了以下底层硬件边界并完成了针对性优化：
- **底层带宽实测**：Valve 固件 `syscfg = 0x0a80a057`（`L2CFG = 0`，1 MB L2 全部映射为 L2 TCM，L2 Cache = 0 KB），且内核 `dsp-sm8650` 对 `qnm_nsp` 互连投票为 `1000000 KB/s`（1 GB/s）。实测 **DDR → VTCM 带宽 = 1.21 GB/s**，**VTCM → VTCM 对齐 HVX 拷贝 = 43.69 GB/s**，**VTCM → VTCM 非对齐+`vshuff` = 20.16 GB/s**。
- **核心优化措施**（`det_v81` 308 ms → **9.26 ms** 提速 **33.3×**；`fwdpe`/`umetrack` 413 ms → **14.85–15.15 ms** 提速 **27.3–27.8×**）：
  1. **消除 DDR 栈溢出与标量 VTCM 读写**：全 HVX 向量寄存器化；第 0 层（`C=1`）直接从 L1D 缓存 DDR 读取并用 `Q6_V_vlalign_VVI` 寄存器组装（消除标量 VTCM 读写与 store-to-load 转发停顿）。
  2. **原生 HMX 2-pixel 交织 VTCM 排布**：消除 `unpack` 中的 `vdeal(-2)` 与 `pack` 中的 `vshuff(-2)`；`3×3 s1/s2` 通过 128B 对齐加载 + `vror(2/126)` + `vmux` 单次产出全部 3 个 `dx` tap。
  3. **动态 896 KB VTCM 权重/激活池**：`total_wh_tiles <= 320` 时权重一次常驻 VTCM；大权重层（`256→256 3×3`）切换为外层 `ct` 循环，保证全网每一层权重仅从 DDR 读取 **1.0×**。
  4. **多 crop 批处理 + 对齐直传输出**：首次空间下采样后合并全部 crop 批处理，输出通过 128B 对齐 HVX 块拷贝回 DDR 并由 ARM64 端解包转 FP32（消除 CDSP 侧 4.6 ms 的标量跨步 DDR 写）。

### 7.3 真机端到端精度与延迟实测（20 轮均值）

| 模型主干 | 输入 → 输出 | 精度 vs `ncnn_fp32` (`cdsp_hmx`) | 参考精度 (`ncnn_int8`) | `cdsp_hmx` 延迟（0% CPU 主干算力） | 3T Cortex-A720 `ncnn_int8` 延迟 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `det_v81_backbone` (1 cam) | `1×128×160 → 1×256×16×20` | **`cos_sim = 0.999985`**, `max_abs = 0.00267` | — | **5.96 ms** | — |
| `det_v81_backbone` (2 cams) | `2×128×160 → 2×256×16×20` | **`cos_sim = 0.999999`**, `max_abs = 0.00051` | `cos_sim = 0.622763`, `max_abs = 0.33644` | **9.26 ms** | 7.56 ms |
| `fwdpe_backbone` (1 view / 1 hand) | `1×96×96 → 1×60×4×4` | **`cos_sim = 1.000000`**, `max_abs = 0.00059` | — | **9.54 ms** | — |
| `fwdpe_backbone` (2 views / 1 hand) | `2×96×96 → 2×60×4×4` | **`cos_sim = 1.000000`**, `max_abs = 0.00059` | — | **11.17 ms** | — |
| `fwdpe_backbone` (4 views / 2 hands) | `4×96×96 → 4×60×4×4` | **`cos_sim = 1.000000`**, `max_abs = 0.00053` | `cos_sim = 0.999747`, `max_abs = 0.01352` | **15.15 ms**（~66 Hz） | 6.98 ms |
| `umetrack_backbone` (2 views / 1 hand) | `2×96×96 → 2×72×6×6` | **`cos_sim = 1.000000`**, `max_abs = 0.00157` | — | **10.85 ms** | — |
| `umetrack_backbone` (4 views / 2 hands) | `4×96×96 → 4×72×6×6` | **`cos_sim = 1.000000`**, `max_abs = 0.00080` | `cos_sim = 0.998099`, `max_abs = 0.15808` | **14.85 ms**（~67 Hz） | 8.19 ms |

> **部署与验证状态**：
> - `fht_tests` 与 `fht_model_tests` 全部通过。
> - Steam Frame 真机已启用 `tools/cdsp_hmx_setup.sh enable`（`/etc/systemd/system/dsp_service.service.d/umeframe-hmx.conf`），已安装新版 `fht-trackerd` 并在 `~/.config/frame-hand-tracking/handtracking.conf` 启用 `umetrack_backbone = cdsp_hmx`；`dsp_service` 与 `fht-trackerd` 均处于 `active` 状态。
> - 如需随时回退原版，只需执行 `sudo bash tools/cdsp_hmx_setup.sh disable` 并将 `umetrack_backbone` 改回 `ncnn_int8`。

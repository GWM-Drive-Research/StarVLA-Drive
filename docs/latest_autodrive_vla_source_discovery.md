# Latest Autonomous-Driving VLA/WMA Source Discovery

Last reviewed: `2026-05-26`

Status: `pass`

## Counts

- Open-source sources: `77`
- Pending no-public-code sources: `12`
- StarVLA mapped frameworks: `72`
- Source buckets: `6`
- DWC real-data pending frameworks: `1`

## Discovery Methods

- GitHub organization scan: xiaomi-research
- GitHub organization scan: xiaomi-mlab
- GitHub organization scan: LiAutoAD
- GitHub organization scan: Huawei
- GitHub repository search: autonomous driving VLA
- GitHub repository search: DriveVLA / NAVSIM / Bench2Drive / driving world model
- Awesome-LLM4AD latest-2026 sweep for public Code rows and no-code project pages
- Project-page follow-up for no-public-code rows such as VLA-World, X-World, UniDrive-WM, and DiffVLA

## Company And University Buckets

| Bucket | Public Sources | Pending Sources | Frameworks | Notes |
| --- | --- | --- | --- | --- |
| Xiaomi Research / Xiaomi EV / Xiaomi MLab | UniDriveVLA<br>OneVL<br>ReCogDrive<br>MindDrive<br>ORION<br>DriveLaW<br>DriveMRP<br>WorldSplat<br>Genesis<br>DGGT<br>DriveFine | none | `UniDriveVLACompat`<br>`OneVLCompat`<br>`ReCogDriveCompat`<br>`MindDriveCompat`<br>`OrionCompat`<br>`DriveLaWCompat`<br>`DriveMRPCompat`<br>`WorldSplatCompat`<br>`GenesisWorldModelCompat`<br>`DGGTCompat` | All discovered public Xiaomi driving VLA/WMA repositories are mirrored or cloned. DriveFine and Genesis remain release-stub/source-only for faithful reproduction until code is released. |
| Li Auto AD | LightVLA<br>DriveVLM<br>DIVE<br>ReconDreamer<br>DriveDreamer4D<br>DriveDreamer-Policy<br>GaussianAD<br>GeoDrive<br>StateTransformer-2 | none | `LightVLACompat`<br>`LiDriveVLMCompat`<br>`LiReconDreamerCompat`<br>`LiDriveDreamer4DCompat`<br>`LiGaussianADCompat`<br>`LiGeoDriveCompat`<br>`StateTransformerPlanner` | Li Auto repositories are tracked separately as driving-native, world-model, project-page, planner-baseline, or robot-VLA transfer rows; source-only rows do not increase faithful SOTA claims. |
| XPENG and XPENG-affiliated work | EvoDriveVLA | XPENG VLA 2.0 / X-World | `EvoDriveVLACompat` | EvoDriveVLA is public and mapped. XPENG VLA 2.0 / X-World has no public Git repository in the current discovery pass and remains pending. |
| Huawei-associated open work | GenieDrive | VLA-World | `GenieDriveCompat` | GenieDrive is public and mapped. VLA-World is tracked as a Huawei-associated project page without a public Git repository in the current discovery pass. |
| University and open academic projects | AutoDrive-R2<br>FSDrive<br>KnowVal<br>Senna<br>WiseAD<br>Drive-JEPA<br>OpenDriveVLA<br>AutoVLA<br>LaST-VLA<br>UniWorldVLA<br>DriveWorld-VLA<br>CoWorld-VLA<br>Impromptu-VLA<br>ChainFlow-VLA<br>DriveMoE<br>WAM-Flow<br>WAM-Diff<br>CoReVLA<br>SimLingo<br>ColaVLA<br>OpenREAD<br>AlphaDrive<br>ReflectDrive<br>DriveVLA-W0<br>VGGDrive<br>ExploreVLA<br>World4Drive<br>UniVLA<br>OpenTau<br>SAMoE-VLA<br>StyleVLA<br>SparseOccVLA<br>ResWorld<br>VectorWorld<br>WorldDrive<br>SNG-VLA<br>ELF-VLA<br>VECTOR-Drive<br>DrivePI<br>DeepSight<br>GSDrive<br>OneDrive<br>AutoDrive-P3<br>Drive My Way<br>DynFlowDrive<br>MindDriver<br>MeanFuser<br>doScenes-VLM-Planning<br>HERMES++<br>R3DPA<br>SimScale<br>RAD-2<br>DVGT-2<br>CoWVLA | UniDrive-WM<br>DiffVLA<br>CriticVLA<br>ProDrive<br>SGDrive<br>LatentVLA<br>DriveVLM-RL<br>Sim2Real-AD<br>UniDWM<br>GEM | `AutoDriveR2Compat`<br>`FSDriveCompat`<br>`KnowValCompat`<br>`SennaCompat`<br>`WiseADCompat`<br>`DriveJEPAPlanner`<br>`OpenDriveVLACompat`<br>`AutoVLACompat`<br>`LaSTVLACompat`<br>`UniWorldVLACompat`<br>`DriveWorldVLACompat`<br>`CoWorldVLACompat`<br>`ImpromptuVLACompat`<br>`ChainFlowVLACompat`<br>`DriveMoECompat`<br>`WAMFlowPlanner`<br>`WAMDiffPlanner`<br>`CoReVLACompat`<br>`SimLingoCompat`<br>`ColaVLACompat`<br>`OpenREADCompat`<br>`AlphaDriveCompat`<br>`ReflectDriveCompat`<br>`DriveVLAW0Compat`<br>`VGGDriveCompat`<br>`ExploreVLACompat`<br>`World4DriveCompat`<br>`SAMoEVLACompat`<br>`StyleVLACompat`<br>`SparseOccVLACompat`<br>`ResWorldCompat`<br>`VectorWorldCompat`<br>`WorldDriveCompat`<br>`SNGVLACompat`<br>`ELFVLACompat`<br>`VECTORDriveCompat`<br>`DrivePICompat`<br>`DeepSightCompat`<br>`GSDriveCompat`<br>`OneDriveCompat`<br>`AutoDriveP3Compat`<br>`DriveMyWayCompat`<br>`DynFlowDriveCompat`<br>`MindDriverCompat`<br>`MeanFuserCompat`<br>`DoScenesVLMPlanningCompat`<br>`HermesV2Compat`<br>`R3DPACompat`<br>`SimScalePlanner`<br>`RAD2Compat`<br>`DVGT2Compat`<br>`CoWVLACompat` | Academic rows include first-class framework mappings, source-only toolchains, and public-stub contracts. Project pages without Git remain pending. |
| NVIDIA Physical AI | Alpamayo 1 | none | `AlpamayoReasoningCompat` | Alpamayo is cloned and mapped as a reasoning/action contract. Gated model and data access stay outside public defaults. |

## DWC Real-Data Rows Still Required

- `R3DPACompat`

## Claim Boundary

Discovery means a public source was found and cloned or mirrored when possible. It does not mean faithful SOTA reproduction, official benchmark comparability, or DWC real-data trainability.

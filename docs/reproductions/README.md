# StarVLA-Drive Reproduction Review Dossiers

- Frameworks: 82
- Verified: 0
- Pending review: 82

Use `reproduction_artifact_overrides.template.json` as a starting point only. Rows must stay `planned` and `pending_review` until real training, official metrics, license review, and claim review are all complete.

| Framework | Dataset | Family | Dossier | Metric Gate | Status |
| --- | --- | --- | --- | --- | --- |
| `DrivingPDMPlanner` | NAVSIM/OpenScene | PDM-style baseline | [drivingpdmplanner.md](drivingpdmplanner.md) | NAVSIM PDMS/EPDMS | `pending_review` |
| `DrivingTransFuserPlanner` | NAVSIM/OpenScene | TransFuser-style baseline | [drivingtransfuserplanner.md](drivingtransfuserplanner.md) | NAVSIM PDMS/EPDMS | `pending_review` |
| `QwenDrivingTrajectory` | nuScenes mini | Direct VLA | [qwendrivingtrajectory.md](qwendrivingtrajectory.md) | nuScenes open-loop debug plus NAVSIM transfer gate | `pending_review` |
| `OpenDriveVLACompat` | nuScenes mini | OpenDriveVLA compatibility | [opendrivevlacompat.md](opendrivevlacompat.md) | nuScenes open-loop debug plus NAVSIM transfer gate | `pending_review` |
| `AutoVLACompat` | nuScenes mini | AutoVLA compatibility | [autovlacompat.md](autovlacompat.md) | supervised finite-loss gate before any RL/reasoning claim | `pending_review` |
| `AutoDriveR2Compat` | nuScenes mini | AutoDrive-R2 compatibility | [autodriver2compat.md](autodriver2compat.md) | nuScenes open-loop plus Waymo waypoint evaluation | `pending_review` |
| `EvoDriveVLACompat` | nuScenes mini | EvoDriveVLA compatibility | [evodrivevlacompat.md](evodrivevlacompat.md) | nuScenes open-loop trajectory evaluation | `pending_review` |
| `FSDriveCompat` | nuScenes mini | FSDrive compatibility | [fsdrivecompat.md](fsdrivecompat.md) | nuScenes L2 and collision-rate evaluation | `pending_review` |
| `KnowValCompat` | nuScenes mini | KnowVal compatibility | [knowvalcompat.md](knowvalcompat.md) | knowledge retrieval and value-model trajectory scoring | `pending_review` |
| `SennaCompat` | nuScenes mini | Senna compatibility | [sennacompat.md](sennacompat.md) | nuScenes planning and meta-action planning accuracy | `pending_review` |
| `ImpromptuVLACompat` | nuScenes mini | Impromptu-VLA compatibility | [impromptuvlacompat.md](impromptuvlacompat.md) | nuScenes open-loop debug plus dataset-transfer audit | `pending_review` |
| `ChainFlowVLACompat` | nuScenes mini | ChainFlow-VLA compatibility | [chainflowvlacompat.md](chainflowvlacompat.md) | nuScenes open-loop plus DriveLM-nuScenes reasoning/VQA | `pending_review` |
| `DiffusionLTFPlanner` | Waymo E2E/WOD-E2E | Diffusion planner | [diffusionltfplanner.md](diffusionltfplanner.md) | Waymo RFS/challenge export | `pending_review` |
| `UniDriveVLACompat` | Bench2Drive | UniDriveVLA compatibility | [unidrivevlacompat.md](unidrivevlacompat.md) | Bench2Drive closed-loop driving score | `pending_review` |
| `SimLingoCompat` | Bench2Drive | SimLingo compatibility | [simlingocompat.md](simlingocompat.md) | Bench2Drive/CARLA closed-loop driving score | `pending_review` |
| `OneVLCompat` | NAVSIM/OpenScene | OneVL compatibility | [onevlcompat.md](onevlcompat.md) | NAVSIM PDMS plus latency audit | `pending_review` |
| `ReCogDriveCompat` | NAVSIM/OpenScene | ReCogDrive compatibility | [recogdrivecompat.md](recogdrivecompat.md) | NAVSIM PDMS plus Bench2Drive transfer gate | `pending_review` |
| `MindDriveCompat` | Bench2Drive | MindDrive compatibility | [minddrivecompat.md](minddrivecompat.md) | Bench2Drive closed-loop driving score | `pending_review` |
| `OrionCompat` | Bench2Drive | ORION compatibility | [orioncompat.md](orioncompat.md) | Bench2Drive closed-loop driving score and success rate | `pending_review` |
| `WiseADCompat` | Bench2Drive | WiseAD compatibility | [wiseadcompat.md](wiseadcompat.md) | LingoQA Lingo-Judge and Carla closed-loop pending | `pending_review` |
| `LaSTVLACompat` | NAVSIM/OpenScene | LaST-VLA compatibility | [lastvlacompat.md](lastvlacompat.md) | NAVSIM PDMS/EPDMS plus latent reasoning ablation | `pending_review` |
| `DriveWorldVLACompat` | nuScenes mini | DriveWorld-VLA compatibility | [driveworldvlacompat.md](driveworldvlacompat.md) | NAVSIM PDMS/EPDMS with world-token supervision | `pending_review` |
| `UniWorldVLACompat` | NAVSIM/OpenScene | UniWorldVLA compatibility | [uniworldvlacompat.md](uniworldvlacompat.md) | NAVSIM PDMS/EPDMS plus world-model generation metrics | `pending_review` |
| `CoWorldVLACompat` | Waymo E2E/WOD-E2E | CoWorld-VLA compatibility | [coworldvlacompat.md](coworldvlacompat.md) | Waymo RFS plus world-model ablation | `pending_review` |
| `DriveVLAW0Compat` | NAVSIM/OpenScene | DriveVLA-W0 compatibility | [drivevlaw0compat.md](drivevlaw0compat.md) | NAVSIM PDMS with world-model pretraining ablation | `pending_review` |
| `VGGDriveCompat` | NAVSIM/OpenScene | VGGDrive compatibility | [vggdrivecompat.md](vggdrivecompat.md) | NAVSIM PDMS plus geometric-grounding ablation | `pending_review` |
| `VLAWorldCompat` | Bench2Drive | VLA-World compatibility | [vlaworldcompat.md](vlaworldcompat.md) | Bench2Drive closed-loop score plus world prediction | `pending_review` |
| `ExploreVLACompat` | NAVSIM/OpenScene | ExploreVLA compatibility | [explorevlacompat.md](explorevlacompat.md) | NAVSIM PDMS plus uncertainty-guided exploration ablation | `pending_review` |
| `LVDriveCompat` | Bench2Drive | LVDrive compatibility | [lvdrivecompat.md](lvdrivecompat.md) | Bench2Drive closed-loop score plus latent visual ablation | `pending_review` |
| `AlpamayoReasoningCompat` | NAVSIM/OpenScene | Alpamayo-style reasoning | [alpamayoreasoningcompat.md](alpamayoreasoningcompat.md) | NAVSIM PDMS/EPDMS plus explanation-quality audit | `pending_review` |
| `ReasoningVLACompat` | NAVSIM/OpenScene | Reasoning-VLA compatibility | [reasoningvlacompat.md](reasoningvlacompat.md) | NAVSIM PDMS/EPDMS plus explanation-quality audit | `pending_review` |
| `MindVLAU1Compat` | Waymo E2E/WOD-E2E | MindVLA-U1 compatibility | [mindvlau1compat.md](mindvlau1compat.md) | Waymo E2E export plus latency gate | `pending_review` |
| `SAMoEVLACompat` | nuScenes mini | SAMoE-VLA compatibility | [samoevlacompat.md](samoevlacompat.md) | nuScenes open-loop debug plus router stability audit | `pending_review` |
| `AutoMoTCompat` | Waymo E2E/WOD-E2E | AutoMoT compatibility | [automotcompat.md](automotcompat.md) | Waymo E2E export plus latency/missed-frame gate | `pending_review` |
| `LatentVLACompat` | nuScenes mini | LatentVLA compatibility | [latentvlacompat.md](latentvlacompat.md) | NAVSIM transfer plus latent-action ablation | `pending_review` |
| `StyleVLACompat` | Bench2Drive | StyleVLA compatibility | [stylevlacompat.md](stylevlacompat.md) | Bench2Drive closed-loop score plus kinematic feasibility metric | `pending_review` |
| `SparseOccVLACompat` | nuScenes mini | SparseOccVLA compatibility | [sparseoccvlacompat.md](sparseoccvlacompat.md) | nuScenes planning plus occupancy/world-label metrics | `pending_review` |
| `ResWorldCompat` | nuScenes mini | ResWorld compatibility | [resworldcompat.md](resworldcompat.md) | nuScenes planning plus NAVSIM transfer | `pending_review` |
| `VectorWorldCompat` | NAVSIM/OpenScene | VectorWorld compatibility | [vectorworldcompat.md](vectorworldcompat.md) | vector rollout realism plus NAVSIM transfer smoke | `pending_review` |
| `WorldDriveCompat` | nuScenes mini | WorldDrive compatibility | [worlddrivecompat.md](worlddrivecompat.md) | nuScenes planning plus future scene generation metrics | `pending_review` |
| `SNGVLACompat` | NAVSIM/OpenScene | SNG-VLA compatibility | [sngvlacompat.md](sngvlacompat.md) | NAVSIM PDMS/EPDMS plus navigation-guidance accuracy | `pending_review` |
| `ELFVLACompat` | NAVSIM/OpenScene | ELF-VLA compatibility | [elfvlacompat.md](elfvlacompat.md) | NAVSIM PDMS/EPDMS plus failure-feedback ablation | `pending_review` |
| `VECTORDriveCompat` | Bench2Drive | VECTOR-Drive compatibility | [vectordrivecompat.md](vectordrivecompat.md) | Bench2Drive driving score plus flow-action decoding audit | `pending_review` |
| `DriveMoECompat` | Bench2Drive | DriveMoE compatibility | [drivemoecompat.md](drivemoecompat.md) | Bench2Drive open-loop and closed-loop driving score | `pending_review` |
| `WAMFlowPlanner` | NAVSIM/OpenScene | WAM-Flow compatibility | [wamflowplanner.md](wamflowplanner.md) | NAVSIM PDMS/EPDMS | `pending_review` |
| `WAMDiffPlanner` | NAVSIM/OpenScene | WAM-Diff compatibility | [wamdiffplanner.md](wamdiffplanner.md) | NAVSIM PDMS/EPDMS | `pending_review` |
| `CoReVLACompat` | Bench2Drive | CoReVLA compatibility | [corevlacompat.md](corevlacompat.md) | Bench2Drive closed-loop long-tail driving score | `pending_review` |
| `ColaVLACompat` | nuScenes mini | ColaVLA compatibility | [colavlacompat.md](colavlacompat.md) | nuScenes open-loop and closed-loop evaluation | `pending_review` |
| `OpenREADCompat` | nuScenes mini | OpenREAD compatibility | [openreadcompat.md](openreadcompat.md) | nuScenes STP-3/UniAD metrics plus Lingo-Judge reasoning | `pending_review` |
| `AlphaDriveCompat` | nuScenes mini | AlphaDrive compatibility | [alphadrivecompat.md](alphadrivecompat.md) | meta-action planning accuracy plus reasoning audit | `pending_review` |
| `ReflectDriveCompat` | NAVSIM/OpenScene | ReflectDrive compatibility | [reflectdrivecompat.md](reflectdrivecompat.md) | NAVSIM safety and PDMS/EPDMS metrics | `pending_review` |
| `DriveLaWCompat` | NAVSIM/OpenScene | DriveLaW compatibility | [drivelawcompat.md](drivelawcompat.md) | NAVSIM PDMS plus video prediction metrics | `pending_review` |
| `DriveMRPCompat` | nuPlan | DriveMRP compatibility | [drivemrpcompat.md](drivemrpcompat.md) | DriveMRP risk accuracy plus nuPlan-derived smoke | `pending_review` |
| `WorldSplatCompat` | nuScenes mini | WorldSplat compatibility | [worldsplatcompat.md](worldsplatcompat.md) | nuScenes 4D scene generation and world-token ablation | `pending_review` |
| `GenesisWorldModelCompat` | nuScenes mini | Genesis compatibility | [genesisworldmodelcompat.md](genesisworldmodelcompat.md) | nuScenes video/LiDAR generation metrics plus downstream perception utility | `pending_review` |
| `DGGTCompat` | nuScenes mini | DGGT compatibility | [dggtcompat.md](dggtcompat.md) | PSNR/SSIM/LPIPS reconstruction metrics plus cross-dataset transfer | `pending_review` |
| `DrivePICompat` | nuScenes mini | DrivePI compatibility | [drivepicompat.md](drivepicompat.md) | nuScenes planning L2/collision plus OpenOcc occupancy/flow metrics | `pending_review` |
| `GenieDriveCompat` | nuScenes mini | GenieDrive compatibility | [geniedrivecompat.md](geniedrivecompat.md) | Occ3D-nuScenes 4D occupancy and occupancy-guided video generation metrics | `pending_review` |
| `World4DriveCompat` | nuScenes mini | World4Drive compatibility | [world4drivecompat.md](world4drivecompat.md) | nuScenes planning plus latent world-model ablation | `pending_review` |
| `DriveJEPAPlanner` | nuScenes mini | Drive-JEPA compatibility | [drivejepaplanner.md](drivejepaplanner.md) | nuScenes open-loop plus NAVSIM transfer gate | `pending_review` |
| `LiDriveVLMCompat` | nuScenes mini | Li Auto DriveVLM compatibility | [lidrivevlmcompat.md](lidrivevlmcompat.md) | nuScenes open-loop plus DriveVLM task metrics | `pending_review` |
| `LightVLACompat` | NAVSIM/OpenScene | Li Auto LightVLA method transfer | [lightvlacompat.md](lightvlacompat.md) | NAVSIM finite-loss plus latency/token-count audit | `pending_review` |
| `CoWVLACompat` | NAVSIM/OpenScene | CoWVLA latent world-motion compatibility | [cowvlacompat.md](cowvlacompat.md) | StarVLA finite-loss gate; no driving SOTA metric without a driving recipe | `pending_review` |
| `LiReconDreamerCompat` | Waymo E2E/WOD-E2E | Li Auto ReconDreamer compatibility | [lirecondreamercompat.md](lirecondreamercompat.md) | Waymo novel-trajectory rendering metrics | `pending_review` |
| `LiDriveDreamer4DCompat` | Waymo E2E/WOD-E2E | Li Auto DriveDreamer4D compatibility | [lidrivedreamer4dcompat.md](lidrivedreamer4dcompat.md) | Waymo 4D reconstruction and synthetic-data metrics | `pending_review` |
| `LiGaussianADCompat` | nuScenes mini | Li Auto GaussianAD compatibility | [ligaussianadcompat.md](ligaussianadcompat.md) | Gaussian-centric planning and scene-representation metrics | `pending_review` |
| `LiGeoDriveCompat` | Waymo E2E/WOD-E2E | Li Auto GeoDrive compatibility | [ligeodrivecompat.md](ligeodrivecompat.md) | 3D spatial-awareness and action-controllability metrics | `pending_review` |
| `StateTransformerPlanner` | nuPlan | StateTransformer-2 planning baseline | [statetransformerplanner.md](statetransformerplanner.md) | nuPlan open-loop and closed-loop simulation | `pending_review` |
| `DeepSightCompat` | Bench2Drive | DeepSight compatibility | [deepsightcompat.md](deepsightcompat.md) | Bench2Drive planning score | `pending_review` |
| `GSDriveCompat` | nuScenes mini | GSDrive compatibility | [gsdrivecompat.md](gsdrivecompat.md) | nuScenes planning plus 3D Gaussian probing metrics | `pending_review` |
| `OneDriveCompat` | NAVSIM/OpenScene | OneDrive compatibility | [onedrivecompat.md](onedrivecompat.md) | NAVSIM PDMS plus nuScenes L2/collision | `pending_review` |
| `AutoDriveP3Compat` | NAVSIM/OpenScene | AutoDrive-P3 compatibility | [autodrivep3compat.md](autodrivep3compat.md) | NAVSIM PDMS plus nuScenes planning | `pending_review` |
| `DriveMyWayCompat` | Bench2Drive | Drive My Way compatibility | [drivemywaycompat.md](drivemywaycompat.md) | Bench2Drive planning and closed-loop score | `pending_review` |
| `DynFlowDriveCompat` | NAVSIM/OpenScene | DynFlowDrive compatibility | [dynflowdrivecompat.md](dynflowdrivecompat.md) | NAVSIM PDMS plus nuScenes planning | `pending_review` |
| `MindDriverCompat` | nuScenes mini | MindDriver compatibility | [minddrivercompat.md](minddrivercompat.md) | nuScenes planning metrics | `pending_review` |
| `MeanFuserCompat` | NAVSIM/OpenScene | MeanFuser compatibility | [meanfusercompat.md](meanfusercompat.md) | NAVSIM PDMS/EPDMS | `pending_review` |
| `DoScenesVLMPlanningCompat` | nuScenes mini | doScenes VLM planning compatibility | [doscenesvlmplanningcompat.md](doscenesvlmplanningcompat.md) | instruction-conditioned planning | `pending_review` |
| `HermesV2Compat` | nuScenes mini | HERMES++ compatibility | [hermesv2compat.md](hermesv2compat.md) | 3D scene understanding and future geometry prediction | `pending_review` |
| `SimScalePlanner` | NAVSIM/OpenScene | SimScale compatibility | [simscaleplanner.md](simscaleplanner.md) | NAVSIM v2 navhard/navtest EPDMS plus sim-real co-training ablation | `pending_review` |
| `RAD2Compat` | nuScenes mini | RAD-2 compatibility | [rad2compat.md](rad2compat.md) | 3DGS RL closed-loop reward and advantage/planning metrics | `pending_review` |
| `DVGT2Compat` | NAVSIM/OpenScene | DVGT-2 compatibility | [dvgt2compat.md](dvgt2compat.md) | NAVSIM closed-loop plus nuScenes open-loop planning and dense-geometry metrics | `pending_review` |
| `R3DPACompat` | KITTI-360 | R3DPA compatibility | [r3dpacompat.md](r3dpacompat.md) | KITTI-360 LiDAR scene generation | `pending_review` |

## Claim Boundary

A dossier row is planning evidence, not a SOTA claim. Promote a row only after the same framework/config has strict real-data training evidence, a dataset official metric artifact, a reviewed upstream recipe, a license note, and approved or locked claim review.

#pragma once
// J1 mini fork, BLACK_COMPILE_ONLY probe only: stands in for the image_symbols.h the recompiler writes into
// generated/game, so the host and SDK runtime sources can be compile-checked for armeabi-v7a before any
// default.xbe exists. Guest addresses are unique fake values (see below); nothing built against this header may run.
//
// Format matters (learned in CI run 6): the real generated header does NOT define a SYM(name) macro.
// It defines SYM_<Name> as bare hex digits of the guest address (e.g. FFFFFE00), and the SDK defines
// SYM(name) itself in runtime/xdk/hle.h as X86_CAT(0x, SYM_##name), pasting the 0x prefix onto those
// digits. So each stub below is a bare `0` -- no parentheses, no suffix -- so the paste yields 0x0.
// Defining SYM(name) here, or SYM_<Name> as (0u), collides with the SDK macro and breaks bink.cpp etc.
//
// Unique addresses (learned in CI run 8): GUEST(name) in hle.h pastes SYM_<Name> onto sub_, so equal
// values redefine the same sub_0 function (bink.cpp). Each symbol therefore gets its own fake guest
// address, sequential from 0x10000 in 0x10 steps -- plausible-looking, distinct, still bare hex digits.
//
// Coverage: 85 distinct SYM(...) names across native/ and src/, 7 SYM_Bink* referenced directly by
// the SDK runtime (runtime/xdk/bink.cpp) and 2 SYM_XPP_* + HAS_XPP_* from runtime/xdk/xapi.cpp
// (run 8), counted 20/12/2026. SYM_D3DDevice_BeginPush/EndPush/SetPalette
// are deliberately absent: src/d3d/d3d8.cpp already defines them under #ifndef guards (with HAS_* flags),
// and defining them here would suppress those flags. Other SYM_<Name> may still hide in SDK sources not
// in this repo; the probe will name them.
#define SYM_BinkClose 10000
#define SYM_BinkDoFrame 10010
#define SYM_BinkNextFrame 10020
#define SYM_BinkOpen 10030
#define SYM_BinkSetSoundOnOff 10040
#define SYM_BinkSetSoundSystem 10050
#define SYM_BinkWait 10060
#define SYM_CDirectSoundStream_AddRef 10070
#define SYM_CDirectSoundStream_Discontinuity 10080
#define SYM_CDirectSoundStream_Flush 10090
#define SYM_CDirectSoundStream_FlushEx 100A0
#define SYM_CDirectSoundStream_GetInfo 100B0
#define SYM_CDirectSoundStream_GetStatus 100C0
#define SYM_CDirectSoundStream_Pause 100D0
#define SYM_CDirectSoundStream_Process 100E0
#define SYM_CDirectSoundStream_Release 100F0
#define SYM_CDirectSoundStream_SetFilter 10100
#define SYM_CDirectSoundStream_SetFormat 10110
#define SYM_CDirectSoundStream_SetFrequency 10120
#define SYM_CDirectSoundStream_SetHeadroom 10130
#define SYM_CDirectSoundStream_SetI3DL2Source 10140
#define SYM_CDirectSoundStream_SetMaxDistance 10150
#define SYM_CDirectSoundStream_SetMinDistance 10160
#define SYM_CDirectSoundStream_SetMixBinVolumes 10170
#define SYM_CDirectSoundStream_SetMixBins 10180
#define SYM_CDirectSoundStream_SetPosition 10190
#define SYM_CDirectSoundStream_SetVelocity 101A0
#define SYM_CDirectSoundStream_SetVolume 101B0
#define SYM_D3D_DeferredTextureState 101C0
#define SYM_D3D_Device 101D0
#define SYM_D3D_DirtyFlags 101E0
#define SYM_D3D_FvfShader 101F0
#define SYM_D3D_IndexData 10200
#define SYM_D3D_RenderState 10210
#define SYM_D3D_SimpleRenderStateEncode 10220
#define SYM_D3D_Streams 10230
#define SYM_D3D_pDevice 10240
#define SYM_DSound_StreamVtable 10250
#define SYM_DSound_StreamVtable2 10260
#define SYM_DirectSoundCreate 10270
#define SYM_DirectSoundCreateBuffer 10280
#define SYM_DirectSoundCreateStream 10290
#define SYM_DirectSoundDoWork 102A0
#define SYM_DirectSoundUseFullHRTF 102B0
#define SYM_DirectSoundUseLightHRTF 102C0
#define SYM_IDirectSoundBuffer_GetCurrentPosition 102D0
#define SYM_IDirectSoundBuffer_GetStatus 102E0
#define SYM_IDirectSoundBuffer_Lock 102F0
#define SYM_IDirectSoundBuffer_Play 10300
#define SYM_IDirectSoundBuffer_Release 10310
#define SYM_IDirectSoundBuffer_SetAllParameters 10320
#define SYM_IDirectSoundBuffer_SetBufferData 10330
#define SYM_IDirectSoundBuffer_SetCurrentPosition 10340
#define SYM_IDirectSoundBuffer_SetFilter 10350
#define SYM_IDirectSoundBuffer_SetFormat 10360
#define SYM_IDirectSoundBuffer_SetFrequency 10370
#define SYM_IDirectSoundBuffer_SetHeadroom 10380
#define SYM_IDirectSoundBuffer_SetI3DL2Source 10390
#define SYM_IDirectSoundBuffer_SetLoopRegion 103A0
#define SYM_IDirectSoundBuffer_SetMaxDistance 103B0
#define SYM_IDirectSoundBuffer_SetMinDistance 103C0
#define SYM_IDirectSoundBuffer_SetMixBinVolumes 103D0
#define SYM_IDirectSoundBuffer_SetMixBins 103E0
#define SYM_IDirectSoundBuffer_SetOutputBuffer 103F0
#define SYM_IDirectSoundBuffer_SetPlayRegion 10400
#define SYM_IDirectSoundBuffer_SetPosition 10410
#define SYM_IDirectSoundBuffer_SetRolloffCurve 10420
#define SYM_IDirectSoundBuffer_SetVelocity 10430
#define SYM_IDirectSoundBuffer_SetVolume 10440
#define SYM_IDirectSoundBuffer_Stop 10450
#define SYM_IDirectSoundBuffer_StopEx 10460
#define SYM_IDirectSoundBuffer_Unlock 10470
#define SYM_IDirectSound_CommitDeferredSettings 10480
#define SYM_IDirectSound_CommitEffectData 10490
#define SYM_IDirectSound_CreateSoundBuffer 104A0
#define SYM_IDirectSound_DownloadEffectsImage 104B0
#define SYM_IDirectSound_EnableHeadphones 104C0
#define SYM_IDirectSound_GetEffectData 104D0
#define SYM_IDirectSound_GetOutputLevels 104E0
#define SYM_IDirectSound_GetSpeakerConfig 104F0
#define SYM_IDirectSound_Release 10500
#define SYM_IDirectSound_SetDistanceFactor 10510
#define SYM_IDirectSound_SetDopplerFactor 10520
#define SYM_IDirectSound_SetEffectData 10530
#define SYM_IDirectSound_SetI3DL2Listener 10540
#define SYM_IDirectSound_SetMixBinHeadroom 10550
#define SYM_IDirectSound_SetOrientation 10560
#define SYM_IDirectSound_SetPosition 10570
#define SYM_IDirectSound_SetRolloffFactor 10580
#define SYM_IDirectSound_SetVelocity 10590
#define SYM_IDirectSound_SynchPlayback 105A0
#define SYM_XAudioDownloadEffectsImage 105B0
#define SYM_XPP_GamepadType 105C0
#define SYM_XPP_MemoryUnitType 105D0
#define HAS_XPP_GamepadType 1
#define HAS_XPP_MemoryUnitType 1

// HAS_<Nome> 1 pra cada simbolo stub: XDK_DATA/XDK_REQUIRE expandem HAS_<Nome>
// (run 12: HAS_D3D_* nao declarados em d3d8.cpp)
#define HAS_BinkClose 1
#define HAS_BinkDoFrame 1
#define HAS_BinkNextFrame 1
#define HAS_BinkOpen 1
#define HAS_BinkSetSoundOnOff 1
#define HAS_BinkSetSoundSystem 1
#define HAS_BinkWait 1
#define HAS_CDirectSoundStream_AddRef 1
#define HAS_CDirectSoundStream_Discontinuity 1
#define HAS_CDirectSoundStream_Flush 1
#define HAS_CDirectSoundStream_FlushEx 1
#define HAS_CDirectSoundStream_GetInfo 1
#define HAS_CDirectSoundStream_GetStatus 1
#define HAS_CDirectSoundStream_Pause 1
#define HAS_CDirectSoundStream_Process 1
#define HAS_CDirectSoundStream_Release 1
#define HAS_CDirectSoundStream_SetFilter 1
#define HAS_CDirectSoundStream_SetFormat 1
#define HAS_CDirectSoundStream_SetFrequency 1
#define HAS_CDirectSoundStream_SetHeadroom 1
#define HAS_CDirectSoundStream_SetI3DL2Source 1
#define HAS_CDirectSoundStream_SetMaxDistance 1
#define HAS_CDirectSoundStream_SetMinDistance 1
#define HAS_CDirectSoundStream_SetMixBinVolumes 1
#define HAS_CDirectSoundStream_SetMixBins 1
#define HAS_CDirectSoundStream_SetPosition 1
#define HAS_CDirectSoundStream_SetVelocity 1
#define HAS_CDirectSoundStream_SetVolume 1
#define HAS_D3D_DeferredTextureState 1
#define HAS_D3D_Device 1
#define HAS_D3D_DirtyFlags 1
#define HAS_D3D_FvfShader 1
#define HAS_D3D_IndexData 1
#define HAS_D3D_RenderState 1
#define HAS_D3D_SimpleRenderStateEncode 1
#define HAS_D3D_Streams 1
#define HAS_D3D_pDevice 1
#define HAS_DSound_StreamVtable 1
#define HAS_DSound_StreamVtable2 1
#define HAS_DirectSoundCreate 1
#define HAS_DirectSoundCreateBuffer 1
#define HAS_DirectSoundCreateStream 1
#define HAS_DirectSoundDoWork 1
#define HAS_DirectSoundUseFullHRTF 1
#define HAS_DirectSoundUseLightHRTF 1
#define HAS_IDirectSoundBuffer_GetCurrentPosition 1
#define HAS_IDirectSoundBuffer_GetStatus 1
#define HAS_IDirectSoundBuffer_Lock 1
#define HAS_IDirectSoundBuffer_Play 1
#define HAS_IDirectSoundBuffer_Release 1
#define HAS_IDirectSoundBuffer_SetAllParameters 1
#define HAS_IDirectSoundBuffer_SetBufferData 1
#define HAS_IDirectSoundBuffer_SetCurrentPosition 1
#define HAS_IDirectSoundBuffer_SetFilter 1
#define HAS_IDirectSoundBuffer_SetFormat 1
#define HAS_IDirectSoundBuffer_SetFrequency 1
#define HAS_IDirectSoundBuffer_SetHeadroom 1
#define HAS_IDirectSoundBuffer_SetI3DL2Source 1
#define HAS_IDirectSoundBuffer_SetLoopRegion 1
#define HAS_IDirectSoundBuffer_SetMaxDistance 1
#define HAS_IDirectSoundBuffer_SetMinDistance 1
#define HAS_IDirectSoundBuffer_SetMixBinVolumes 1
#define HAS_IDirectSoundBuffer_SetMixBins 1
#define HAS_IDirectSoundBuffer_SetOutputBuffer 1
#define HAS_IDirectSoundBuffer_SetPlayRegion 1
#define HAS_IDirectSoundBuffer_SetPosition 1
#define HAS_IDirectSoundBuffer_SetRolloffCurve 1
#define HAS_IDirectSoundBuffer_SetVelocity 1
#define HAS_IDirectSoundBuffer_SetVolume 1
#define HAS_IDirectSoundBuffer_Stop 1
#define HAS_IDirectSoundBuffer_StopEx 1
#define HAS_IDirectSoundBuffer_Unlock 1
#define HAS_IDirectSound_CommitDeferredSettings 1
#define HAS_IDirectSound_CommitEffectData 1
#define HAS_IDirectSound_CreateSoundBuffer 1
#define HAS_IDirectSound_DownloadEffectsImage 1
#define HAS_IDirectSound_EnableHeadphones 1
#define HAS_IDirectSound_GetEffectData 1
#define HAS_IDirectSound_GetOutputLevels 1
#define HAS_IDirectSound_GetSpeakerConfig 1
#define HAS_IDirectSound_Release 1
#define HAS_IDirectSound_SetDistanceFactor 1
#define HAS_IDirectSound_SetDopplerFactor 1
#define HAS_IDirectSound_SetEffectData 1
#define HAS_IDirectSound_SetI3DL2Listener 1
#define HAS_IDirectSound_SetMixBinHeadroom 1
#define HAS_IDirectSound_SetOrientation 1
#define HAS_IDirectSound_SetPosition 1
#define HAS_IDirectSound_SetRolloffFactor 1
#define HAS_IDirectSound_SetVelocity 1
#define HAS_IDirectSound_SynchPlayback 1
#define HAS_XAudioDownloadEffectsImage 1

// nome do executavel guest no header gerado real (run 14: game_files.cpp)
#define IMAGE_XBE "default.xbe"
// run 19 (full link): symbols the SDK/host reference that the earlier grep missed
#define SYM_BinkGetSummary 105E0
#define HAS_BinkGetSummary 1
#define SYM_D3DDevice_LightEnable 105F0
#define HAS_D3DDevice_LightEnable 1
#define SYM_D3DDevice_SetLight 10600
#define HAS_D3DDevice_SetLight 1
#define SYM_Lock2DSurface 10610
#define HAS_Lock2DSurface 1
#define SYM_XLaunchNewImageA 10620
#define HAS_XLaunchNewImageA 1

#pragma once
// J1 mini fork, BLACK_COMPILE_ONLY probe only: stands in for the image_symbols.h the recompiler writes into
// generated/game, so the host and SDK runtime sources can be compile-checked for armeabi-v7a before any
// default.xbe exists. Every guest address is 0; nothing built against this header may run.
//
// Format matters (learned in CI run 6): the real generated header does NOT define a SYM(name) macro.
// It defines SYM_<Name> as bare hex digits of the guest address (e.g. FFFFFE00), and the SDK defines
// SYM(name) itself in runtime/xdk/hle.h as X86_CAT(0x, SYM_##name), pasting the 0x prefix onto those
// digits. So each stub below is a bare `0` -- no parentheses, no suffix -- so the paste yields 0x0.
// Defining SYM(name) here, or SYM_<Name> as (0u), collides with the SDK macro and breaks bink.cpp etc.
//
// Coverage: 85 distinct SYM(...) names across native/ and src/ plus 7 SYM_Bink* referenced directly by
// the SDK runtime (runtime/xdk/bink.cpp), counted 20/12/2026. SYM_D3DDevice_BeginPush/EndPush/SetPalette
// are deliberately absent: src/d3d/d3d8.cpp already defines them under #ifndef guards (with HAS_* flags),
// and defining them here would suppress those flags. Other SYM_<Name> may still hide in SDK sources not
// in this repo; the probe will name them.
#define SYM_BinkClose 0
#define SYM_BinkDoFrame 0
#define SYM_BinkNextFrame 0
#define SYM_BinkOpen 0
#define SYM_BinkSetSoundOnOff 0
#define SYM_BinkSetSoundSystem 0
#define SYM_BinkWait 0
#define SYM_CDirectSoundStream_AddRef 0
#define SYM_CDirectSoundStream_Discontinuity 0
#define SYM_CDirectSoundStream_Flush 0
#define SYM_CDirectSoundStream_FlushEx 0
#define SYM_CDirectSoundStream_GetInfo 0
#define SYM_CDirectSoundStream_GetStatus 0
#define SYM_CDirectSoundStream_Pause 0
#define SYM_CDirectSoundStream_Process 0
#define SYM_CDirectSoundStream_Release 0
#define SYM_CDirectSoundStream_SetFilter 0
#define SYM_CDirectSoundStream_SetFormat 0
#define SYM_CDirectSoundStream_SetFrequency 0
#define SYM_CDirectSoundStream_SetHeadroom 0
#define SYM_CDirectSoundStream_SetI3DL2Source 0
#define SYM_CDirectSoundStream_SetMaxDistance 0
#define SYM_CDirectSoundStream_SetMinDistance 0
#define SYM_CDirectSoundStream_SetMixBinVolumes 0
#define SYM_CDirectSoundStream_SetMixBins 0
#define SYM_CDirectSoundStream_SetPosition 0
#define SYM_CDirectSoundStream_SetVelocity 0
#define SYM_CDirectSoundStream_SetVolume 0
#define SYM_D3D_DeferredTextureState 0
#define SYM_D3D_Device 0
#define SYM_D3D_DirtyFlags 0
#define SYM_D3D_FvfShader 0
#define SYM_D3D_IndexData 0
#define SYM_D3D_RenderState 0
#define SYM_D3D_SimpleRenderStateEncode 0
#define SYM_D3D_Streams 0
#define SYM_D3D_pDevice 0
#define SYM_DSound_StreamVtable 0
#define SYM_DSound_StreamVtable2 0
#define SYM_DirectSoundCreate 0
#define SYM_DirectSoundCreateBuffer 0
#define SYM_DirectSoundCreateStream 0
#define SYM_DirectSoundDoWork 0
#define SYM_DirectSoundUseFullHRTF 0
#define SYM_DirectSoundUseLightHRTF 0
#define SYM_IDirectSoundBuffer_GetCurrentPosition 0
#define SYM_IDirectSoundBuffer_GetStatus 0
#define SYM_IDirectSoundBuffer_Lock 0
#define SYM_IDirectSoundBuffer_Play 0
#define SYM_IDirectSoundBuffer_Release 0
#define SYM_IDirectSoundBuffer_SetAllParameters 0
#define SYM_IDirectSoundBuffer_SetBufferData 0
#define SYM_IDirectSoundBuffer_SetCurrentPosition 0
#define SYM_IDirectSoundBuffer_SetFilter 0
#define SYM_IDirectSoundBuffer_SetFormat 0
#define SYM_IDirectSoundBuffer_SetFrequency 0
#define SYM_IDirectSoundBuffer_SetHeadroom 0
#define SYM_IDirectSoundBuffer_SetI3DL2Source 0
#define SYM_IDirectSoundBuffer_SetLoopRegion 0
#define SYM_IDirectSoundBuffer_SetMaxDistance 0
#define SYM_IDirectSoundBuffer_SetMinDistance 0
#define SYM_IDirectSoundBuffer_SetMixBinVolumes 0
#define SYM_IDirectSoundBuffer_SetMixBins 0
#define SYM_IDirectSoundBuffer_SetOutputBuffer 0
#define SYM_IDirectSoundBuffer_SetPlayRegion 0
#define SYM_IDirectSoundBuffer_SetPosition 0
#define SYM_IDirectSoundBuffer_SetRolloffCurve 0
#define SYM_IDirectSoundBuffer_SetVelocity 0
#define SYM_IDirectSoundBuffer_SetVolume 0
#define SYM_IDirectSoundBuffer_Stop 0
#define SYM_IDirectSoundBuffer_StopEx 0
#define SYM_IDirectSoundBuffer_Unlock 0
#define SYM_IDirectSound_CommitDeferredSettings 0
#define SYM_IDirectSound_CommitEffectData 0
#define SYM_IDirectSound_CreateSoundBuffer 0
#define SYM_IDirectSound_DownloadEffectsImage 0
#define SYM_IDirectSound_EnableHeadphones 0
#define SYM_IDirectSound_GetEffectData 0
#define SYM_IDirectSound_GetOutputLevels 0
#define SYM_IDirectSound_GetSpeakerConfig 0
#define SYM_IDirectSound_Release 0
#define SYM_IDirectSound_SetDistanceFactor 0
#define SYM_IDirectSound_SetDopplerFactor 0
#define SYM_IDirectSound_SetEffectData 0
#define SYM_IDirectSound_SetI3DL2Listener 0
#define SYM_IDirectSound_SetMixBinHeadroom 0
#define SYM_IDirectSound_SetOrientation 0
#define SYM_IDirectSound_SetPosition 0
#define SYM_IDirectSound_SetRolloffFactor 0
#define SYM_IDirectSound_SetVelocity 0
#define SYM_IDirectSound_SynchPlayback 0
#define SYM_XAudioDownloadEffectsImage 0

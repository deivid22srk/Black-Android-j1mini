# Black no Galaxy J1 mini — fork M1

Fork do [Black-Android](https://github.com/RanggaCasper/Black-Android) (port nativo não-oficial do *Black*
de Xbox original: código x86 recompilado estaticamente pra C++, SDL3) adaptado pro **Galaxy J1 mini
SM-J105B**: armeabi-v7a (32 bits), Mali-400 OpenGL ES 2.0 **sem Vulkan**, 959 MB de RAM, Android 10
(API 29), tela 480x800. O upstream pede arm64 + Vulkan 1.1 + 4 GB — nada disso existe aqui.

**Estado honesto (20/12/2026): isto ainda não é o jogo.** O M0 provou no aparelho real um APK
armeabi-v7a com GLES2 rodando (59 FPS com 200 draws/frame) e mediu que `memfd_create` **falha** no kernel
do J1. O M1 (este diff) deixa o fork compilando um APK stub instalável e um probe de compilação do host
em 32 bits. Backend GLES2, código recompilado e gameplay são os marcos seguintes. Nenhuma garantia de
jogabilidade; cada marco tem critério de morte na auditoria do projeto.

## Marcos

| Marco | O quê | Estado |
|---|---|---|
| M0 | Toolchain armv7 + GLES2 provado no J1, FPS real, `memfd_create` medido | ✅ feito no aparelho |
| M1 | Fork + Actions: APK stub armeabi-v7a abre no J1; host/runtime compilando arm32 (probe) | 🔧 este diff, aguardando primeiro run no Actions |
| M2 | Backend GLES2 novo atrás de `gpu::Backend` (substitui `native/vulkan.cpp`, 3.426 linhas) | ⏳ |
| M3 | Código do jogo recompilado pra arm32 (recompilador em runner Windows) | ⏳ precisa do `default.xbe` Xbox EUA/Europa da cópia legal do dono |
| M4 | Boot até o menu no J1, shaders HLSL→GLSL ES 1.00 | ⏳ |
| M5 | Gameplay: primeira missão, FPS medido, cortes de memória/textura | ⏳ |

## O que o M1 mudou

- `app/build.gradle`: ABI por propriedade, default `armeabi-v7a` (`-PblackAbi=arm64-v8a` volta ao upstream);
  `-PblackStub=true` força o stub.
- `AndroidManifest.xml`: removida a exigência de Vulkan (GLES2 continua exigido).
- `CMakeLists.txt`: modo `BLACK_STUB` (automático sem `generated/game`: `libmain.so` é só
  `native/stub_main.cpp`, janela SDL + triângulo GLES2 + log de GPU/FPS); modo `BLACK_COMPILE_ONLY`
  (compila host + runtime do SDK pra ABI alvo contra `native/stub_generated/`, sem linkar); em
  armeabi-v7a exclui `vulkan.cpp`/`vk_shader.cpp`, linka `EGL GLESv2`, ImGui OpenGL3 ES2, sem alinhamento
  de página 16 KB (só arm64).
- `native/main.cpp`: janela `SDL_WINDOW_OPENGL` com contexto ES 2.0 quando `BLACK_GLES2`.
- `native/compat/crt.h`: fallback do `memfd_create` pra arquivo anônimo (`O_TMPFILE`/unlink), porque a
  syscall não existe no kernel do J1 — sem isso a guest memory do SDK nem aloca.
- `.github/workflows/build-j1mini.yml`: job `stub-apk` (ubuntu, sobe o APK como artifact e confere que é
  armeabi-v7a) + job `host-compile-probe` (`continue-on-error`: o log dele é onde as possíveis suposições
  de 64 bits do SDK aparecem). O workflow upstream de release ficou só manual: ele precisa do
  `ci/default.xbe.enc`, que **não** veio pra este fork.
- Nenhum arquivo do jogo neste repo, cifrado ou não. `.gitignore` já cobre `/assets/`, `/iso/`,
  `/generated/`.

## Como buildar

CI: push em qualquer branch dispara `build-j1mini.yml`; baixe o artifact `Black-J1mini-stub-<n>.apk`,
instale no J1 (`adb install -r`) e abra — tela com triângulo girando e log `BLACK-STUB` no logcat com
GPU, limites GL e FPS.

Local (sem jogo): Android SDK platform 34, NDK `28.2.13676358`, CMake `3.31.6`, JDK 17, e
`./gradlew assembleRelease -PblackAbi=armeabi-v7a`. Sem `generated/game` o stub entra sozinho.

Build completo (com jogo): igual ao upstream — `default.xbe` da **sua cópia legal** do *Black* de Xbox
(EUA/Europa) em `assets/`, `build.bat` num Windows pra recompilar, depois Gradle. Em armeabi-v7a o link
completo ainda **não existe**: falta o backend GLES2 do M2 (`gpu::CreateBackend` mora no `vulkan.cpp`
excluído). Em arm64 o caminho upstream segue intacto.

## O que falta / riscos conhecidos

1. **Backend GLES2 (M2)** — estimativa 1.500–2.500 linhas atrás da interface `gpu::Backend`
   (`Init/Clear/Draw/Copy/Present/Sync/...`). Shaders HLSL→GLSL ES 1.00 com limites duros da Mali-400
   (varyings/uniforms); pixel shaders com register combiners podem não caber.
2. **Runtime/código gerado assumindo 64 bits** — a maior incógnita. O probe do M1 responde a parte de
   compilação; o código recompilado só no M3.
3. **`default.xbe` legal** — sem ele não há M3. Arquivos do jogo ficam no aparelho (pasta `Black` no SD),
   nunca no repo.
4. **Memória** — orçamento desenhado pra ~450–550 MB de processo (guest 64 MB + texturas ≤128 MB com
   ETC1/RGB565 e downscale + render ~320x533, efeitos desligados). Os buffers atuais (upload 32 MB × 3
   frames, cache de 1.024 texturas sem teto de bytes) precisam dos cortes do M2/M5.
5. **SDL3 em armv7** é caminho pouco testado upstream; plano B é SDL2.

*Black* é marca dos respectivos donos; projeto não-oficial, sem afiliação. Nenhum asset do jogo é
distribuído aqui — você fornece os arquivos da sua cópia legal.

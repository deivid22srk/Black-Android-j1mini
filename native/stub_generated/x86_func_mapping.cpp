// J1 mini fork, BLACK_FULL_STUB / BLACK_COMPILE_ONLY: stand-in for the recompiler's x86_func_mapping.cpp.
// The real file is generated from default.xbe on a Windows runner (milestone M3). This one defines
// every __imp__sub_<guest addr> the host/game sources reference directly (hooks wrapping original
// game functions) as an honest no-op that logs once: without game code there is nothing to call,
// and pretending otherwise would fake gameplay. It also lets the full host+runtime+GLES2 backend
// link into libmain.so before any default.xbe exists (M2 link criterion).
#include <android/log.h>
struct X86Context;
namespace {
void StubGuest(const char* name) {
    static bool logged = false;
    if (!logged) {
        logged = true;
        __android_log_print(ANDROID_LOG_WARN, "BLACK-FULLSTUB",
            "guest function %s called but no game code in this build (stub no-op)", name);
    }
}
}  // namespace

extern "C" void __imp__sub_00020D90(X86Context&, unsigned char*) { StubGuest("__imp__sub_00020D90"); }
extern "C" void __imp__sub_00082210(X86Context&, unsigned char*) { StubGuest("__imp__sub_00082210"); }
extern "C" void __imp__sub_000BE3F0(X86Context&, unsigned char*) { StubGuest("__imp__sub_000BE3F0"); }
extern "C" void __imp__sub_000C2C50(X86Context&, unsigned char*) { StubGuest("__imp__sub_000C2C50"); }
extern "C" void __imp__sub_000D3740(X86Context&, unsigned char*) { StubGuest("__imp__sub_000D3740"); }
extern "C" void __imp__sub_000D6850(X86Context&, unsigned char*) { StubGuest("__imp__sub_000D6850"); }
extern "C" void __imp__sub_000D6AA0(X86Context&, unsigned char*) { StubGuest("__imp__sub_000D6AA0"); }
extern "C" void __imp__sub_000D6C00(X86Context&, unsigned char*) { StubGuest("__imp__sub_000D6C00"); }
extern "C" void __imp__sub_000D99A0(X86Context&, unsigned char*) { StubGuest("__imp__sub_000D99A0"); }
extern "C" void __imp__sub_000DA4B0(X86Context&, unsigned char*) { StubGuest("__imp__sub_000DA4B0"); }
extern "C" void __imp__sub_00115030(X86Context&, unsigned char*) { StubGuest("__imp__sub_00115030"); }
extern "C" void __imp__sub_0011B890(X86Context&, unsigned char*) { StubGuest("__imp__sub_0011B890"); }
extern "C" void __imp__sub_001217C0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001217C0"); }
extern "C" void __imp__sub_00124CF0(X86Context&, unsigned char*) { StubGuest("__imp__sub_00124CF0"); }
extern "C" void __imp__sub_00124F30(X86Context&, unsigned char*) { StubGuest("__imp__sub_00124F30"); }
extern "C" void __imp__sub_0013FC20(X86Context&, unsigned char*) { StubGuest("__imp__sub_0013FC20"); }
extern "C" void __imp__sub_00159910(X86Context&, unsigned char*) { StubGuest("__imp__sub_00159910"); }
extern "C" void __imp__sub_0015F2E0(X86Context&, unsigned char*) { StubGuest("__imp__sub_0015F2E0"); }
extern "C" void __imp__sub_00165300(X86Context&, unsigned char*) { StubGuest("__imp__sub_00165300"); }
extern "C" void __imp__sub_00165AD0(X86Context&, unsigned char*) { StubGuest("__imp__sub_00165AD0"); }
extern "C" void __imp__sub_00168E20(X86Context&, unsigned char*) { StubGuest("__imp__sub_00168E20"); }
extern "C" void __imp__sub_001690D0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001690D0"); }
extern "C" void __imp__sub_0016B1E0(X86Context&, unsigned char*) { StubGuest("__imp__sub_0016B1E0"); }
extern "C" void __imp__sub_0016BAA0(X86Context&, unsigned char*) { StubGuest("__imp__sub_0016BAA0"); }
extern "C" void __imp__sub_0016C440(X86Context&, unsigned char*) { StubGuest("__imp__sub_0016C440"); }
extern "C" void __imp__sub_0016C4C0(X86Context&, unsigned char*) { StubGuest("__imp__sub_0016C4C0"); }
extern "C" void __imp__sub_0016C510(X86Context&, unsigned char*) { StubGuest("__imp__sub_0016C510"); }
extern "C" void __imp__sub_0016FC40(X86Context&, unsigned char*) { StubGuest("__imp__sub_0016FC40"); }
extern "C" void __imp__sub_001700B0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001700B0"); }
extern "C" void __imp__sub_00171A10(X86Context&, unsigned char*) { StubGuest("__imp__sub_00171A10"); }
extern "C" void __imp__sub_00173650(X86Context&, unsigned char*) { StubGuest("__imp__sub_00173650"); }
extern "C" void __imp__sub_00173C30(X86Context&, unsigned char*) { StubGuest("__imp__sub_00173C30"); }
extern "C" void __imp__sub_00176F60(X86Context&, unsigned char*) { StubGuest("__imp__sub_00176F60"); }
extern "C" void __imp__sub_001772E0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001772E0"); }
extern "C" void __imp__sub_001777A0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001777A0"); }
extern "C" void __imp__sub_00178C20(X86Context&, unsigned char*) { StubGuest("__imp__sub_00178C20"); }
extern "C" void __imp__sub_0017B130(X86Context&, unsigned char*) { StubGuest("__imp__sub_0017B130"); }
extern "C" void __imp__sub_001BAA40(X86Context&, unsigned char*) { StubGuest("__imp__sub_001BAA40"); }
extern "C" void __imp__sub_001BAF70(X86Context&, unsigned char*) { StubGuest("__imp__sub_001BAF70"); }
extern "C" void __imp__sub_001CEE10(X86Context&, unsigned char*) { StubGuest("__imp__sub_001CEE10"); }
extern "C" void __imp__sub_001D2860(X86Context&, unsigned char*) { StubGuest("__imp__sub_001D2860"); }
extern "C" void __imp__sub_001D3790(X86Context&, unsigned char*) { StubGuest("__imp__sub_001D3790"); }
extern "C" void __imp__sub_001DFD90(X86Context&, unsigned char*) { StubGuest("__imp__sub_001DFD90"); }
extern "C" void __imp__sub_001E0EB0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001E0EB0"); }
extern "C" void __imp__sub_001E5FA0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001E5FA0"); }
extern "C" void __imp__sub_001E74B0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001E74B0"); }
extern "C" void __imp__sub_001E8830(X86Context&, unsigned char*) { StubGuest("__imp__sub_001E8830"); }
extern "C" void __imp__sub_001EEFD0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001EEFD0"); }
extern "C" void __imp__sub_001F0860(X86Context&, unsigned char*) { StubGuest("__imp__sub_001F0860"); }
extern "C" void __imp__sub_001F3140(X86Context&, unsigned char*) { StubGuest("__imp__sub_001F3140"); }
extern "C" void __imp__sub_001F3A80(X86Context&, unsigned char*) { StubGuest("__imp__sub_001F3A80"); }
extern "C" void __imp__sub_001FB560(X86Context&, unsigned char*) { StubGuest("__imp__sub_001FB560"); }
extern "C" void __imp__sub_001FBCE0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001FBCE0"); }
extern "C" void __imp__sub_001FE1D0(X86Context&, unsigned char*) { StubGuest("__imp__sub_001FE1D0"); }
extern "C" void __imp__sub_0026E9C0(X86Context&, unsigned char*) { StubGuest("__imp__sub_0026E9C0"); }

// run 19: dispatch/boot symbols the generated mapping normally provides. Empty/honest values:
// no guest code exists in this build, so the mapping is empty and the entry point is 0;
// dispatch::Init/boot must cope or fail loudly in the log -- never fake a game entry.
extern "C" const unsigned int X86CodeBase = 0x10000;
extern "C" const unsigned int X86CodeEnd = 0x10630;
extern "C" const unsigned int X86EntryPoint = 0;
extern "C" const void* const X86FuncMappings[] = {nullptr};
extern "C" const void* const X86Continuations[] = {nullptr};
extern "C" void __imp__sub_10010(X86Context&, unsigned char*) { StubGuest("__imp__sub_10010"); }
extern "C" void __imp__sub_10020(X86Context&, unsigned char*) { StubGuest("__imp__sub_10020"); }
// run 21: guest wrappers for the SYM added in ciclo3
extern "C" void __imp__sub_105E0(X86Context&, unsigned char*) { StubGuest("__imp__sub_105E0"); }
extern "C" void __imp__sub_105F0(X86Context&, unsigned char*) { StubGuest("__imp__sub_105F0"); }
extern "C" void __imp__sub_10600(X86Context&, unsigned char*) { StubGuest("__imp__sub_10600"); }
extern "C" void __imp__sub_10610(X86Context&, unsigned char*) { StubGuest("__imp__sub_10610"); }
extern "C" void __imp__sub_10620(X86Context&, unsigned char*) { StubGuest("__imp__sub_10620"); }

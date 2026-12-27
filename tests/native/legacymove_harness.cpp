/*
 * Host process for tests/test_legacymove_dll.py.
 *
 * LegacyMove patches the import table of the process EXE, so its hooks can only be exercised from an
 * EXE that imports CreateFileW / ReadFile / GetOverlappedResult / CancelIoEx / CloseHandle itself.
 * This program creates the PSM1 channel named by the LM_TEST_SHM environment variable (the test DLL is
 * compiled with the same private name), marks slot 0 active, loads the DLL, runs one scenario against
 * the virtual PS Move and prints "key=value" lines that the Python test checks.
 *
 * Usage: legacymove_harness.exe <dll path> <scenario>
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const wchar_t* kVirtPath =
    L"\\\\?\\hid#vid_054c&pid_0c5e&col01#legacypscam_vpmove_0#{4d1e55b2-f16f-11cf-88cb-001111000030}";

static uint8_t* g_view = nullptr;
static volatile LONG g_stopWriter = 0;

static void Out(const char* key, long long value) {
    printf("%s=%lld\n", key, value);
    fflush(stdout);
}

// Keeps the channel alive like the app does (the DLL drops a writer whose seq stops changing).
static DWORD WINAPI WriterProc(LPVOID) {
    volatile uint32_t* seq = reinterpret_cast<volatile uint32_t*>(g_view + 8);
    uint32_t s = *seq;
    while (InterlockedCompareExchange(&g_stopWriter, 0, 0) == 0) {
        *seq = s + 1u;
        MemoryBarrier();
        *seq = s + 2u;
        s += 2u;
        Sleep(5);
    }
    return 0;
}

struct Read {
    OVERLAPPED ov;
    uint8_t    buf[64];
    BOOL       ret;
    DWORD      err;
};

static void Issue(HANDLE h, Read& r, bool withEvent) {
    memset(&r.ov, 0, sizeof(r.ov));
    memset(r.buf, 0xCC, sizeof(r.buf));
    r.ov.hEvent = withEvent ? CreateEventW(nullptr, TRUE, FALSE, nullptr) : nullptr;
    r.ret = ReadFile(h, r.buf, sizeof(r.buf), nullptr, &r.ov);
    r.err = r.ret ? 0u : GetLastError();
}

// Waits for the read's own event, then reports its final result without waiting again.
static void Report(HANDLE h, Read& r, const char* name, DWORD waitMs) {
    char key[64];
    snprintf(key, sizeof(key), "%s_issue_ret", name);
    Out(key, r.ret);
    snprintf(key, sizeof(key), "%s_issue_err", name);
    Out(key, (long long)r.err);
    if (r.ov.hEvent != nullptr) {
        DWORD w = WaitForSingleObject(r.ov.hEvent, waitMs);
        snprintf(key, sizeof(key), "%s_signaled", name);
        Out(key, w == WAIT_OBJECT_0 ? 1 : 0);
    }
    snprintf(key, sizeof(key), "%s_completed", name);
    Out(key, HasOverlappedIoCompleted(&r.ov) ? 1 : 0);
    DWORD n = 0;
    BOOL ok = GetOverlappedResult(h, &r.ov, &n, FALSE);
    snprintf(key, sizeof(key), "%s_gor", name);
    Out(key, ok);
    snprintf(key, sizeof(key), "%s_gor_err", name);
    Out(key, ok ? 0 : (long long)GetLastError());
    snprintf(key, sizeof(key), "%s_bytes", name);
    Out(key, (long long)n);
    snprintf(key, sizeof(key), "%s_report_id", name);
    Out(key, r.buf[0]);
    snprintf(key, sizeof(key), "%s_seq4", name);
    Out(key, r.buf[4] & 0x0F);
}

static HANDLE OpenVirtualMove() {
    HANDLE h = CreateFileW(kVirtPath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    Out("open_ok", h != INVALID_HANDLE_VALUE ? 1 : 0);
    return h;
}

static int RunScenario(const char* scenario) {
    HANDLE h = OpenVirtualMove();
    if (h == INVALID_HANDLE_VALUE) return 3;

    if (strcmp(scenario, "single") == 0) {
        // The usual game loop: one OVERLAPPED reused for every report.
        Read r = {};
        r.ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE ev = r.ov.hEvent;
        int good = 0;
        ULONGLONG t0 = GetTickCount64();
        for (int i = 0; i < 20; ++i) {
            memset(&r.ov, 0, sizeof(r.ov));
            r.ov.hEvent = ev;
            BOOL ok = ReadFile(h, r.buf, sizeof(r.buf), nullptr, &r.ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) break;
            DWORD n = 0;
            if (GetOverlappedResult(h, &r.ov, &n, TRUE) && n == 49 && r.buf[0] == 0x01) ++good;
        }
        Out("single_good", good);
        Out("single_ms", (long long)(GetTickCount64() - t0));
    } else if (strcmp(scenario, "concurrent") == 0) {
        Read r1 = {}, r2 = {}, r3 = {};
        Issue(h, r1, true);   // first report is due at once
        Issue(h, r2, true);   // these two are pending at the same time
        Issue(h, r3, true);
        Report(h, r1, "r1", 1000);
        Report(h, r2, "r2", 1000);
        Report(h, r3, "r3", 1000);
    } else if (strcmp(scenario, "cancel_all") == 0) {
        Read r1 = {}, r2 = {}, r3 = {};
        Issue(h, r1, true);
        Issue(h, r2, true);
        Issue(h, r3, true);
        Out("cancel_ret", CancelIoEx(h, nullptr));
        Report(h, r2, "r2", 500);
        Report(h, r3, "r3", 500);
    } else if (strcmp(scenario, "cancel_one") == 0) {
        Read r1 = {}, r2 = {}, r3 = {};
        Issue(h, r1, true);
        Issue(h, r2, true);
        Issue(h, r3, true);
        Out("cancel_ret", CancelIoEx(h, &r3.ov));
        Report(h, r2, "r2", 1000);
        Report(h, r3, "r3", 500);
    } else if (strcmp(scenario, "close_pending") == 0) {
        Read r1 = {}, r2 = {}, r3 = {};
        Issue(h, r1, true);
        Issue(h, r2, true);
        Issue(h, r3, true);
        Out("close_ret", CloseHandle(h));
        h = INVALID_HANDLE_VALUE;
        Report(h, r2, "r2", 500);
        Report(h, r3, "r3", 500);
    } else if (strcmp(scenario, "null_event_gor") == 0) {
        Read r1 = {}, r2 = {};
        Issue(h, r1, false);
        Issue(h, r2, false);  // pending, no event: GetOverlappedResult(bWait=TRUE) must wait on the handle
        Out("r1_issue_ret", r1.ret);
        Out("r2_issue_err", (long long)r2.err);
        DWORD n = 0;
        ULONGLONG t0 = GetTickCount64();
        BOOL ok = GetOverlappedResult(h, &r2.ov, &n, TRUE);
        Out("r2_gor", ok);
        Out("r2_gor_err", ok ? 0 : (long long)GetLastError());
        Out("r2_bytes", (long long)n);
        Out("r2_report_id", r2.buf[0]);
        Out("r2_wait_ms", (long long)(GetTickCount64() - t0));
    } else if (strcmp(scenario, "null_event_handle") == 0) {
        Read r1 = {}, r2 = {};
        Issue(h, r1, false);
        Issue(h, r2, false);  // the file handle itself is signaled when an event-less read completes
        Out("r2_issue_err", (long long)r2.err);
        DWORD w = WaitForSingleObject(h, 1000);
        Out("handle_signaled", w == WAIT_OBJECT_0 ? 1 : 0);
        Out("r2_completed", HasOverlappedIoCompleted(&r2.ov) ? 1 : 0);
        Out("r2_report_id", r2.buf[0]);
    } else if (strcmp(scenario, "reissue") == 0) {
        // r2's OVERLAPPED is issued again, into another buffer, while its first request is still pending:
        // the second request replaces the first, which must never complete.
        Read r1 = {}, r2 = {}, r3 = {};
        uint8_t oldBuf[64];
        memset(oldBuf, 0xCC, sizeof(oldBuf));
        Issue(h, r1, true);
        memset(r2.buf, 0xCC, sizeof(r2.buf));
        r2.ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE ev2 = r2.ov.hEvent;
        BOOL firstRet = ReadFile(h, oldBuf, sizeof(oldBuf), nullptr, &r2.ov);
        Out("r2_first_issue_err", firstRet ? 0 : (long long)GetLastError());
        memset(&r2.ov, 0, sizeof(r2.ov));
        r2.ov.hEvent = ev2;
        r2.ret = ReadFile(h, r2.buf, sizeof(r2.buf), nullptr, &r2.ov);
        r2.err = r2.ret ? 0u : GetLastError();
        Issue(h, r3, true);
        Report(h, r1, "r1", 1000);
        Report(h, r2, "r2", 1000);
        ResetEvent(ev2);
        Report(h, r3, "r3", 1000);
        Out("r2_completed_again", WaitForSingleObject(ev2, 50) == WAIT_OBJECT_0 ? 1 : 0);
        int touched = 0;
        for (size_t i = 0; i < sizeof(oldBuf); ++i) {
            if (oldBuf[i] != 0xCC) ++touched;
        }
        Out("old_buf_touched", touched);
    } else if (strcmp(scenario, "device_lost") == 0) {
        // The app hides the virtual Move (PSM1 active = 0) while two reads are pending
        Read r1 = {}, r2 = {}, r3 = {};
        Issue(h, r1, true);
        Issue(h, r2, true);
        Issue(h, r3, true);
        InterlockedExchange(reinterpret_cast<volatile LONG*>(g_view + 12), 0);
        Report(h, r2, "r2", 1000);
        Report(h, r3, "r3", 1000);
    } else if (strcmp(scenario, "queue_full") == 0) {
        // 16 overlapped reads may be pending at once; the 17th is refused. One attempt is conclusive when
        // r0 completed at once and no pending read completed before the 17th was issued.
        static Read r0;
        static Read reads[17];
        int attempts = 0;
        int pendingOk = 0;
        int completedEarly = 0;
        for (attempts = 1; attempts <= 5; ++attempts) {
            Issue(h, r0, true);
            for (int i = 0; i < 17; ++i) Issue(h, reads[i], true);
            completedEarly = 0;
            for (int i = 0; i < 16; ++i) {
                if (HasOverlappedIoCompleted(&reads[i].ov)) ++completedEarly;
            }
            pendingOk = 0;
            for (int i = 0; i < 16; ++i) {
                if (!reads[i].ret && reads[i].err == ERROR_IO_PENDING) ++pendingOk;
            }
            CancelIoEx(h, nullptr);
            for (int i = 0; i < 17; ++i) {
                if (!reads[i].ret && reads[i].err == ERROR_IO_PENDING) WaitForSingleObject(reads[i].ov.hEvent, 500);
            }
            if (r0.ret && completedEarly == 0) break;
            Sleep(20);  // let the next report fall due so r0 completes at once again
        }
        Out("attempts", attempts);
        Out("r0_issue_ret", r0.ret);
        Out("completed_early", completedEarly);
        Out("pending_ok", pendingOk);
        Out("r17_issue_ret", reads[16].ret);
        Out("r17_issue_err", (long long)reads[16].err);
    } else {
        Out("unknown_scenario", 1);
        return 2;
    }
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: legacymove_harness <dll> <scenario>\n");
        return 2;
    }
    wchar_t shmName[256] = {};
    if (GetEnvironmentVariableW(L"LM_TEST_SHM", shmName, 256) == 0 ||
        wcsncmp(shmName, L"Local\\LegacyPSMoveState_", 24) != 0 || wcsstr(shmName, L"_lmio") == nullptr) {
        fprintf(stderr, "LM_TEST_SHM must name a private test channel\n");
        return 2;
    }
    HANDLE hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, 128, shmName);
    if (!hMap) return 4;
    g_view = static_cast<uint8_t*>(MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, 128));
    if (!g_view) return 4;
    memset(g_view, 0, 128);
    const uint32_t magic = 0x314D5350u, version = 1u, seq = 2u, active = 1u;
    memcpy(g_view + 0, &magic, 4);
    memcpy(g_view + 4, &version, 4);
    memcpy(g_view + 8, &seq, 4);
    memcpy(g_view + 12, &active, 4);
    const int16_t accelY = 4400;
    memcpy(g_view + 30, &accelY, 2);
    HANDLE writer = CreateThread(nullptr, 0, WriterProc, nullptr, 0, nullptr);

    wchar_t dllPath[MAX_PATH] = {};
    MultiByteToWideChar(CP_UTF8, 0, argv[1], -1, dllPath, MAX_PATH);
    HMODULE dll = LoadLibraryW(dllPath);
    if (!dll) {
        fprintf(stderr, "LoadLibraryW failed: %lu\n", GetLastError());
        return 5;
    }
    typedef int (WINAPI *GetHookCountFn)();
    GetHookCountFn getHookCount = reinterpret_cast<GetHookCountFn>(GetProcAddress(dll, "LegacyMove_GetHookCount"));
    Out("hook_count", getHookCount ? getHookCount() : -1);

    int rc = RunScenario(argv[2]);

    InterlockedExchange(&g_stopWriter, 1);
    if (writer) WaitForSingleObject(writer, 1000);
    Out("done", 1);
    return rc;
}

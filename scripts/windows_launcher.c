/* Windows x64 WSL launcher. Run from Explorer without a console.
 * Build with MinGW: x86_64-w64-mingw32-gcc -Os -municode -mwindows -o ViolinTranscriber.exe launcher.c -lshell32
 */
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#else
/* Win64 ABI for cross-linking with GNU binutils on Debian without MinGW headers. */
#include <stddef.h>
#include <stdint.h>
typedef void *HANDLE;
typedef uint32_t DWORD;
typedef struct { DWORD length; void *descriptor; int inherit; } SECURITY_ATTRIBUTES;
typedef struct {
    DWORD cb;
    wchar_t *reserved, *desktop, *title;
    DWORD x, y, width, height, cols, rows, fill, dwFlags;
    uint16_t show, reserved_size;
    void *reserved_ptr;
    HANDLE hStdInput, hStdOutput, hStdError;
} STARTUPINFOW;
typedef struct {
    HANDLE hProcess, hThread;
    DWORD process_id, thread_id;
} PROCESS_INFORMATION;
_Static_assert(sizeof(STARTUPINFOW)==104 && sizeof(PROCESS_INFORMATION)==24 && sizeof(wchar_t)==2,"Win64 ABI required");
extern DWORD GetSystemDirectoryW(wchar_t *,DWORD);
extern DWORD GetEnvironmentVariableW(const wchar_t *,wchar_t *,DWORD);
extern HANDLE CreateFileW(const wchar_t *,DWORD,DWORD,SECURITY_ATTRIBUTES *,DWORD,DWORD,HANDLE);
extern int CreateProcessW(const wchar_t *,wchar_t *,void *,void *,int,DWORD,void *,const wchar_t *,STARTUPINFOW *,PROCESS_INFORMATION *);
extern DWORD WaitForSingleObject(HANDLE,DWORD);
extern int GetExitCodeProcess(HANDLE,DWORD *);
extern int CloseHandle(HANDLE);
extern int MessageBoxW(HANDLE,const wchar_t *,const wchar_t *,unsigned);
extern HANDLE ShellExecuteW(HANDLE,const wchar_t *,const wchar_t *,const wchar_t *,const wchar_t *,int);
extern _Noreturn void ExitProcess(DWORD);
#define INVALID_HANDLE_VALUE ((HANDLE)-1)
#define GENERIC_READ 0x80000000
#define GENERIC_WRITE 0x40000000
#define FILE_SHARE_READ 1
#define FILE_SHARE_WRITE 2
#define OPEN_EXISTING 3
#define CREATE_ALWAYS 2
#define FILE_ATTRIBUTE_NORMAL 128
#define CREATE_NO_WINDOW 0x08000000
#define STARTF_USESTDHANDLES 0x100
#endif

static wchar_t command[] = L"wsl.exe --distribution Debian --exec /bin/bash ./scripts/start-wsl.sh";
static const wchar_t title[] = L"ViolinTranscriber";
static wchar_t system_path[32768], project[32768], log_path[32768];

static DWORD run_app(void) {
    unsigned n = GetSystemDirectoryW(system_path,32768);
    unsigned home = GetEnvironmentVariableW(L"USERPROFILE",project,32768);
    if (!n || n >= 32750 || !home || home >= 32680) {
        MessageBoxW(NULL,L"Windows system or user profile path unavailable.",title,0x10);
        return 1;
    }
    const wchar_t *suffix=L"\\wsl.exe";
    for (unsigned i=0; suffix[i]; i++) system_path[n+i]=suffix[i];
    suffix=L"\\ViolinTranscriber";
    for (unsigned i=0; suffix[i]; i++) project[home++]=suffix[i];
    for (unsigned i=0; i<home; i++) log_path[i]=project[i];
    suffix=L"\\dist\\ViolinTranscriber-start.log";
    for (unsigned i=0; suffix[i]; i++) log_path[home+i]=suffix[i];

    SECURITY_ATTRIBUTES inherit={sizeof(SECURITY_ATTRIBUTES),NULL,1};
    STARTUPINFOW startup={.cb=sizeof(STARTUPINFOW), .dwFlags=STARTF_USESTDHANDLES};
    PROCESS_INFORMATION child;
    startup.hStdInput=CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,
                                  &inherit,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
    startup.hStdOutput=CreateFileW(log_path,GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,
                                   &inherit,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,NULL);
    startup.hStdError=startup.hStdOutput;
    if (startup.hStdInput==INVALID_HANDLE_VALUE || startup.hStdOutput==INVALID_HANDLE_VALUE) {
        MessageBoxW(NULL,L"Cannot open the startup log. Expected project folder:\n"
                         L"%USERPROFILE%\\ViolinTranscriber\\dist",title,0x10);
        return 1;
    }
    int started=CreateProcessW(system_path,command,NULL,NULL,1,CREATE_NO_WINDOW,NULL,project,&startup,&child);
    CloseHandle(startup.hStdInput);
    CloseHandle(startup.hStdOutput);
    if (!started) {
        MessageBoxW(NULL,L"Windows could not start System32\\wsl.exe. Check your WSL installation.",title,0x10);
        return 1;
    }
    CloseHandle(child.hThread);
    DWORD code=1;
    if (WaitForSingleObject(child.hProcess,0xffffffff)==0)
        GetExitCodeProcess(child.hProcess,&code);
    CloseHandle(child.hProcess);
    if (code) {
        MessageBoxW(NULL,L"Startup failed. Click OK to open the WSL and Python output.\n\n"
                         L"%USERPROFILE%\\ViolinTranscriber\\dist\\ViolinTranscriber-start.log",title,0x10);
        ShellExecuteW(NULL,L"open",log_path,NULL,NULL,1);
    }
    return code;
}

#ifdef _WIN32
int WINAPI wWinMain(HINSTANCE current,HINSTANCE previous,PWSTR arguments,int show) {
    return (int)run_app();
}
#else
void launch(void) {
    ExitProcess(run_app());
}
#endif

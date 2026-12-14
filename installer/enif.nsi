; Enif per-user Windows setup (NSIS 3). Built by scripts/package.ps1:
;   makensis /DVERSION=0.1.0-beta.1 /DVI_VERSION=0.1.0.0 /DSRC=<dir> /DOUTFILE=<file> installer\enif.nsi
; SRC holds enif-gui.exe, enif.exe, LICENSE.txt, THIRD-PARTY-NOTICES.txt.
;
; Installs to %LOCALAPPDATA%\Programs\enif without admin rights, with a Start
; menu shortcut and an Installed apps entry. No PATH changes.
;
; The in-app updater runs this setup with /S /UPDATE: it waits up to 30 s for
; running Enif processes to close, replaces the binaries, and starts Enif again.
; Uninstall removes only installed files; settings in %APPDATA%\rennerdo30\enif\config
; and models, runtimes and accounts in %LOCALAPPDATA%\rennerdo30\enif\data stay untouched.

!macro REQUIRE name
  !ifndef ${name}
    !error "Pass /D${name}=..."
  !endif
!macroend
!insertmacro REQUIRE VERSION
!insertmacro REQUIRE VI_VERSION
!insertmacro REQUIRE SRC
!insertmacro REQUIRE OUTFILE

Unicode true
ManifestDPIAware true
RequestExecutionLevel user
SetCompressor /SOLID lzma

!include MUI2.nsh
!include LogicLib.nsh
!include FileFunc.nsh

!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\enif"

Name "Enif"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\enif"
InstallDirRegKey HKCU "${UNINSTALL_KEY}" "InstallLocation"
BrandingText "Enif ${VERSION}"

VIProductVersion "${VI_VERSION}"
VIAddVersionKey "ProductName" "Enif"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "FileDescription" "Enif ${VERSION} setup"
VIAddVersionKey "LegalCopyright" "MIT License"

!define MUI_ICON "..\crates\enif-gui\enif.ico"
!define MUI_UNICON "..\crates\enif-gui\enif.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\enif-gui.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Start Enif"

!insertmacro MUI_PAGE_LICENSE "${SRC}\LICENSE.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Var Update

Function .onInit
  StrCpy $Update 0
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/UPDATE" $1
  ${IfNot} ${Errors}
    StrCpy $Update 1
  ${EndIf}
FunctionEnd

; A running enif-gui.exe cannot be replaced. Interactive runs prompt to close it;
; silent runs (the in-app updater) wait up to 30 s for Enif to exit, then fail.
!macro WAIT_FOR_ENIF un
Function ${un}WaitForEnif
  StrCpy $2 0
  retry:
  ${IfNot} ${FileExists} "$INSTDIR\enif-gui.exe"
    Return
  ${EndIf}
  ClearErrors
  FileOpen $0 "$INSTDIR\enif-gui.exe" a
  ${IfNot} ${Errors}
    FileClose $0
    Return
  ${EndIf}
  IfSilent wait
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Enif is running. Close every Enif window, then choose Retry." /SD IDCANCEL IDRETRY retry
  SetErrorLevel 2
  Quit
  wait:
  ${If} $2 >= 60
    SetErrorLevel 2
    Quit
  ${EndIf}
  Sleep 500
  IntOp $2 $2 + 1
  Goto retry
FunctionEnd
!macroend
!insertmacro WAIT_FOR_ENIF ""
!insertmacro WAIT_FOR_ENIF "un."

Section "Enif"
  Call WaitForEnif
  SetOutPath "$INSTDIR"
  File "${SRC}\enif-gui.exe"
  File "${SRC}\enif.exe"
  File "${SRC}\LICENSE.txt"
  File "${SRC}\THIRD-PARTY-NOTICES.txt"
  WriteUninstaller "$INSTDIR\uninstall.exe"
  ; Recreate the shortcut with an explicit icon so it never keeps an older one.
  Delete "$SMPROGRAMS\Enif.lnk"
  CreateShortcut "$SMPROGRAMS\Enif.lnk" "$INSTDIR\enif-gui.exe" "" "$INSTDIR\enif-gui.exe" 0
  ; Explorer caches icons of shortcuts and pinned taskbar buttons; after replacing the exe, tell
  ; it to reload them (SHCNE_UPDATEITEM for the exe, SHCNE_ASSOCCHANGED for the icon cache).
  System::Call 'shell32::SHChangeNotify(i 0x00002000, i 0x0005, w "$INSTDIR\enif-gui.exe", i 0)'
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0x1000, i 0, i 0)'

  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "Enif"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "rennerdo30"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "URLInfoAbout" "https://github.com/rennerdo30/enif"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\enif-gui.exe,0"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "EstimatedSize" "$0"

  ${If} $Update == 1
    Exec '"$INSTDIR\enif-gui.exe"'
  ${EndIf}
SectionEnd

Section "Uninstall"
  Call un.WaitForEnif
  Delete "$INSTDIR\enif-gui.exe"
  Delete "$INSTDIR\enif.exe"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\THIRD-PARTY-NOTICES.txt"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\Enif.lnk"
  DeleteRegKey HKCU "${UNINSTALL_KEY}"
SectionEnd

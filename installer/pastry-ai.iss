; The pastry recognition add-on for Adad. Built by build_pastry_ai.bat.
#define MyVersion "1.0.0"

[Setup]
AppId={{B0C6B7C4-6C0E-4A53-9D0E-5B8C5B7E21A4}
AppName=Adad Pastry AI
AppVersion={#MyVersion}
AppPublisher=Bans, Inc.
DefaultDirName={autopf}\AdadPastryAI
DisableDirPage=yes
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
; Adad keeps the program open while the pastry counter is on screen
CloseApplications=yes
RestartApplications=no
OutputDir=..\dist-ai
OutputBaseFilename=adad-pastry-ai-setup-{#MyVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=Adad Pastry AI

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist-ai\adad-pastry-ai\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Registry]
; where Adad looks for it (core/services/pastry_ai.py)
Root: HKLM; Subkey: "SOFTWARE\Bans\AdadPastryAI"; ValueType: string; ValueName: "InstallDir"; ValueData: "{app}"; Flags: uninsdeletekey
Root: HKLM; Subkey: "SOFTWARE\Bans\AdadPastryAI"; ValueType: string; ValueName: "Version"; ValueData: "{#MyVersion}"

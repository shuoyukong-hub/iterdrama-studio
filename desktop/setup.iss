[Setup]
AppId={{46DBE615-77B4-499C-B3DD-D331982F5BB9}
AppName=IterDrama
AppVersion={#ProductVersion}
VersionInfoVersion={#ProductVersion}.0
DefaultDirName={localappdata}\Programs\IterDrama
DefaultGroupName=IterDrama
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
OutputDir=release
OutputBaseFilename=IterDrama-Setup-{#ProductVersion}-x64
SetupIconFile=assets\studio.ico
UninstallDisplayIcon={app}\IterDrama.exe
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=yes
CloseApplications=yes
[Files]
Source: "本地语音克隆.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\IterDrama\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\IterDrama"; Filename: "{app}\IterDrama.exe"
Name: "{autodesktop}\IterDrama"; Filename: "{app}\IterDrama.exe"; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
[Run]
Filename: "{app}\IterDrama.exe"; Description: "Launch IterDrama"; Flags: nowait postinstall skipifsilent


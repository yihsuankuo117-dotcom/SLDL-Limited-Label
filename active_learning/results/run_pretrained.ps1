Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED: keep system from idle-sleeping while this script runs
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
Set-Location "C:\Users\user\B12303033-sldl\SLDL-Limited-Label\active_learning"
& "$env:USERPROFILE\anaconda3\envs\pytorch_img\python.exe" -u scripts\train_resnet.py --pretrained --seeds 0 1 2 3 4 --resume --data-dir ..\..\1126lab\data *> results\run_pretrained.log

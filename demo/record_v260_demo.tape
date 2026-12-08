# Charm vhs tape: ~18s KVHawk v2.6.0 daily-driver demo
# Render: vhs demo/record_v260_demo.tape
Output demo/kvhawk_v260_demo.gif
# Output demo/kvhawk_v260_demo.svg   # uncomment for SVG too

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 700
Set Padding 16
Set TypingSpeed 40ms

Type "kvhawk --help" Enter
Sleep 3s
Ctrl+L
Type "kvhawk --skipcutscene" Enter
Sleep 3s
Ctrl+L
Type 'kvhawk brief "entry points" --max-tokens 300' Enter
Sleep 4s
Ctrl+L
Type "kvhawk handoff" Enter
Sleep 4s

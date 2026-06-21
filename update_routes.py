import os
import glob

vtype_dist = """    <vTypeDistribution id="vietnam_traffic">
        <vType id="motorcycle" vClass="motorcycle" guiShape="motorcycle" accel="3.0" decel="4.5" length="2.5" minGap="1.0" maxSpeed="13.89" probability="0.64"/>
        <vType id="car"        vClass="passenger"  guiShape="passenger"  accel="2.6" decel="4.5" length="5.0" minGap="2.5" maxSpeed="13.89" probability="0.20"/>
        <vType id="bus"        vClass="bus"        guiShape="bus"        accel="1.2" decel="4.0" length="12.0" minGap="3.0" maxSpeed="11.11" probability="0.15"/>
        <vType id="emergency"  vClass="emergency"  guiShape="emergency"  accel="3.5" decel="5.0" length="6.0" minGap="2.5" maxSpeed="20.0" probability="0.01"/>
    </vTypeDistribution>"""

old_vtype = """    <vType id="car"
           accel="2.6" decel="4.5" sigma="0.5"
           length="5" minGap="2.5" maxSpeed="13.89"
           guiShape="passenger"/>"""

for fpath in glob.glob("sumo/routes_*.rou.xml"):
    with open(fpath, "r", encoding="utf-8") as f:
        content = f.read()

    # Revert accidental probability overwrite in med
    if "med" in fpath:
        content = content.replace('probability="0.0556"', 'probability="0.0250"')
        content = content.replace('probability="0.0185"', 'probability="0.0083"')
        
    if "vietnam_traffic" not in content:
        content = content.replace(old_vtype, vtype_dist)
        content = content.replace('type="car"', 'type="vietnam_traffic"')
    
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(content)
        
print("Updated all routes!")

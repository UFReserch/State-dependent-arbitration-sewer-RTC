"""Execute the frozen submitted RTC using externally held confidential assets."""
from pathlib import Path
import argparse,json
from controller import build_controller

def main():
    p=argparse.ArgumentParser();p.add_argument('--private-manifest',type=Path,required=True)
    p.add_argument('--source-inp',type=Path,required=True);p.add_argument('--runtime-inp',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda')
    a=p.parse_args();public=Path(__file__).resolve().parents[1]
    if any(x.resolve().is_relative_to(public) for x in [a.private_manifest,a.source_inp,a.runtime_inp,a.output]):
        raise ValueError('Private assets, network inputs and simulation outputs must stay outside the upload directory')
    if a.output.exists() and any(a.output.iterdir()):raise FileExistsError('Use a new external output directory')
    c,g,s,mask,_,_=build_controller('proposed',a.source_inp,private_manifest=a.private_manifest,device=a.device)
    from rtc.simulation_loop import run_authoritative_closed_loop
    from rtc.target_write_audit import audit_target_write_readback_v127
    r=run_authoritative_closed_loop(inp_path=a.runtime_inp,output_dir=a.output,run_id='run',
        sensor_nodes=s,controller=c,control_start_minutes=60,control_update_seconds=600,
        observation_update_seconds=300,record_stride_seconds=300,exact_global_peak=False,
        supervisory_actuator_ids=tuple(x for x,b in zip(g.actuator_ids,mask) if b))
    report=audit_target_write_readback_v127(metadata_path=r.metadata_path)
    if not report['passed'] or abs(r.flow_routing_error_pct)>1:raise RuntimeError('Execution audit failed')
    print(json.dumps({'control_channels':int(mask.sum()),'decisions':r.decisions,'target_write_audit':report}))
if __name__=='__main__':main()

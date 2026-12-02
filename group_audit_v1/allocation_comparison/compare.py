from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
for domain, path in [('source',root/'pilot.py'), ('real',root/'real_dev/pilot.py')]:
    out=Path(__file__).resolve().parent/domain
    out.mkdir(exist_ok=True)
    source=path.read_text(encoding='utf-8-sig')
    start=source.index('                for name,vol in [')
    stop=source.index('                    estimate=',start)
    source=source[:start]+"                counts_left=budget-2*len(rest)\n                proportional=allocate(size**2,size,counts_left)\n                uncertain=allocate(size**2*np.array([uncert[r].mean() for r in rest]),size,counts_left)\n                pair_variance=np.array([trace_cov(vec[p]) for p in pilot])\n                gain=np.sum(size**2*(1/proportional-1/uncertain)*pair_variance)\n                half=(proportional+uncertain)/2\n                blend=half.astype(int)\n                frac_order=np.argsort(-(half-blend),kind='stable')\n                blend[frac_order[:counts_left-blend.sum()]]+=1\n                for name,n in [('proportional',proportional),('uncertainty',uncertain),\n                               ('half_mix',blend),('pilot_switch',uncertain if gain>0 else proportional)]:\n"+source[stop:]
    source=source[:source.index("    print('group-curvature vs proportional")]+source[source.index("if __name__=='__main__':"):]
    source=source.replace("allocation=','.join(map(str,n))","choose_uncertainty=bool(gain>0),allocation=','.join(map(str,n))")
    program=out/'pilot.py'
    program.write_text(source,encoding='utf-8')
    subprocess.run([sys.executable,'-B',str(program)],cwd=out,check=True)


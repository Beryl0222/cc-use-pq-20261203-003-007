/**
 * 两片不相交道路范围的试算情景。
 *
 * 网格取一条狭长走廊：道路 A 在左侧、道路 B 在右侧，二者之间留出非道路缓冲格。
 * 起始只有雨（湿雪/冻粒为零），冷却是在输运途中经相态转换才产生冻粒——
 * 这正是“按输入为零跳过某相态会漏掉后续贡献”的情形。
 *
 * iceFlip 切换第二时段冻粒（相态 2）的位移方向：
 *   false 时冻粒漂向域外，道路 B 收不到转换来源；
 *   true  时冻粒折回，原先在范围外的转换来源变成不可省略，
 *          依赖锥、道路 B 的冻粒沉积与计算范围随之变化。
 */
import { integer, need } from '../grid/mesh.js';
import { PHASES, type PhaseMotion } from '../grid/transport.js';
import { scenario as parseScenario, type Scenario } from './input.js';

export interface RoadDemo {
  scenario:Scenario;
  roadA:{x0:number;y0:number;x1:number;y1:number};
  roadB:{x0:number;y0:number;x1:number;y1:number};
}

export function roadDemo(width=12, height=3, steps=5, iceFlip=false):RoadDemo {
  integer(width,'横向格数',6,40);
  integer(height,'纵向格数',1,8);
  integer(steps,'时间步数',3,12);
  const nx=width, ny=height, cells=nx*ny;
  const axes=(count:number)=>{const rows=[0];for(let i=0;i<count;i++)rows.push(rows[i]+1);return rows;};
  const grid={x:axes(nx),y:axes(ny)};

  // 只有左侧一片雨；三相态顺序 rain/wetSnow/ice，后两者起始为零。
  const mass=new Float64Array(cells*PHASES);
  for(let j=0;j<ny;j++) {
    const n=j*nx+1;
    mass[n*PHASES]=8;       // 雨
    mass[n*PHASES+1]=0;     // 湿雪
    mass[n*PHASES+2]=0;     // 冻粒
  }

  const buildSteps=()=>Array.from({length:steps},(_,t)=>{
    // 雨与湿雪整体向右平流；冻粒默认更快向右（易出界），翻转时第二时段折向左。
    const dxRain=new Float64Array(cells).fill(.95);
    const dxSnow=new Float64Array(cells).fill(.8);
    const dxIce=new Float64Array(cells);
    const dy=new Float64Array(cells).fill(0);
    for(let i=0;i<cells;i++) {
      const flip = iceFlip && t===1;
      dxIce[i]=flip?-2.2:2.4;
    }
    const motion:PhaseMotion={dx:[dxRain,dxSnow,dxIce],
      dy:[dy.slice(),dy.slice(),dy.slice()]};
    // 地面逐步降温，约第二时段起把雨转换成冻粒；暖层保留少量湿雪。
    const surface=new Float64Array(cells).fill(3-2.6*t);
    const aloft=new Float64Array(cells).fill(-2+ .5*t);
    const humidity=new Float64Array(cells).fill(.6);
    const fallout=new Float64Array(cells*PHASES);
    for(let i=0;i<cells;i++){fallout[i*PHASES]=.04;fallout[i*PHASES+1]=.1;fallout[i*PHASES+2]=.16;}
    const injection=new Float64Array(cells*PHASES); // 无额外入流，突出转换来源
    return {motion,air:{surface,aloft,humidity,duration:.9},fallout,injection};
  });

  const rawSteps=buildSteps();
  const scenarioInput={
    label:iceFlip?'双道路-冻粒折回':'双道路-基准',
    grid,mass:[...mass],
    steps:rawSteps.map(s=>({
      dxPhase:s.motion.dx.map(a=>[...a]),dyPhase:s.motion.dy.map(a=>[...a]),
      surface:[...s.air.surface],aloft:[...s.air.aloft],humidity:[...s.air.humidity],
      duration:s.air.duration,fallout:[...s.fallout],injection:[...s.injection],
    })),
    stations:[],
    controls:{warm:0,freeze:0,moisture:0},
    options:{memory:8*1024*1024,gradient:false,strategy:'auto' as const},
  };
  // 延迟引入避免顶层循环依赖。
  const scenario=parseScenario(scenarioInput);

  // 道路 A 占左段两列，道路 B 占右段两列，中间留至少两列缓冲。
  const roadA={x0:0,y0:0,x1:2,y1:ny};
  const roadB={x0:nx-2,y0:0,x1:nx,y1:ny};
  need(roadB.x0-roadA.x1>=2,'两片道路之间须留有非道路缓冲格');
  return {scenario,roadA,roadB};
}

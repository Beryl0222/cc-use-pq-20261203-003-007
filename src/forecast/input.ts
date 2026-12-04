/** 预报运行和本地产物共有的外部输入。 */
import { Mesh, flag, integer, list, need, number, object, text, vector } from '../grid/mesh.js';
import { PHASES, toPhaseMotion, type Motion, type PhaseMotion } from '../grid/transport.js';
import { defaults, type Atmosphere, type Controls } from '../physics/phase.js';
import { readStations, type Station } from '../sensors/footprint.js';

export interface Forcing {
  motion:PhaseMotion;
  air:Atmosphere;
  fallout:Float64Array;
  injection:Float64Array;
}
export interface Options {
  memory:number;
  gradient:boolean;
  strategy:'auto'|'full'|'checkpoint';
}
export interface Scenario {
  label:string;
  mesh:Mesh;
  initial:Float64Array;
  steps:Forcing[];
  stations:Station[];
  controls:Controls;
  options:Options;
}

const controlNames = ['warm','freeze','moisture'] as const;
export function controls(raw:unknown):Controls {
  const doc=object(raw,[],controlNames);
  const fallback=defaults();
  return {
    warm:number(doc.warm??fallback.warm,'暖层偏移',-30,30),
    freeze:number(doc.freeze??fallback.freeze,'地面偏移',-30,30),
    moisture:number(doc.moisture??fallback.moisture,'水汽偏移',-15,15),
  };
}

function parsingOptions(raw:unknown):Options {
  const d=object(raw,[],['memory','gradient','strategy']);
  const strategy=d.strategy??'auto';
  need(strategy==='auto'||strategy==='full'||strategy==='checkpoint','执行方式无效');
  return {
    memory:integer(d.memory??64*1024**2,'数组预算',1024,2**31),
    gradient:flag(d.gradient??false,'是否回传梯度'),
    strategy,
  };
}

function parseMotion(raw:Record<string,unknown>,m:Mesh):PhaseMotion {
  const fields=Object.keys(raw).filter(k=>k.startsWith('dx')||k.startsWith('dy'));
  const perPhase=fields.some(k=>/^(dx|dy)Phase$/.test(k));
  need(fields.every(k=>perPhase?/^(dx|dy)Phase$/.test(k):/^(dx|dy)$/.test(k)),
    '位移只能给出共享的 dx/dy 或按相态的 dxPhase/dyPhase，不能混用');
  if(perPhase) {
    const dx=list(raw.dxPhase,'横向相态位移',PHASES,PHASES,(v)=>vector(v,'横向相态位移',m.size,-1e7,1e7));
    const dy=list(raw.dyPhase,'纵向相态位移',PHASES,PHASES,(v)=>vector(v,'纵向相态位移',m.size,-1e7,1e7));
    return {dx:[dx[0],dx[1],dx[2]],dy:[dy[0],dy[1],dy[2]]};
  }
  const motion:Motion={dx:vector(raw.dx,'横向位移',m.size,-1e7,1e7),
    dy:vector(raw.dy,'纵向位移',m.size,-1e7,1e7)};
  return toPhaseMotion(motion);
}

function forcing(raw:unknown,m:Mesh):Forcing {
  const f=object(raw,['surface','aloft','humidity','duration','fallout','injection'],
    ['dx','dy','dxPhase','dyPhase']);
  need(Object.hasOwn(f,'dx')||Object.hasOwn(f,'dxPhase'),'缺少位移场');
  return {
    motion:parseMotion(f,m),
    air:{
      surface:vector(f.surface,'地面温度',m.size,-80,70),
      aloft:vector(f.aloft,'暖层温度',m.size,-80,70),
      humidity:vector(f.humidity,'湿度归一量',m.size,0,1),
      duration:number(f.duration,'时间步长',1e-6,8),
    },
    fallout:vector(f.fallout,'沉积系数',m.size*PHASES,0,20),
    injection:vector(f.injection,'已知入流',m.size*PHASES,0,1e8),
  };
}

export function scenario(raw:unknown):Scenario {
  const d=object(raw,['label','grid','mass','steps','stations'],['controls','options']);
  const geometry=object(d.grid,['x','y']);
  const mesh=new Mesh(geometry.x,geometry.y);
  const steps=list(d.steps,'天气步',1,200,(s)=>forcing(s,mesh));
  return {
    label:text(d.label,'运行编号'),mesh,initial:vector(d.mass,'起始量',mesh.size*PHASES,0,1e8),
    steps,stations:readStations(d.stations,steps.length),
    controls:controls(d.controls??{}),options:parsingOptions(d.options??{}),
  };
}

export function document(s:Scenario) {
  return {
    label:s.label,grid:s.mesh.document(),mass:[...s.initial],
    steps:s.steps.map(step=>({
      dxPhase:step.motion.dx.map(a=>[...a]),dyPhase:step.motion.dy.map(a=>[...a]),
      surface:[...step.air.surface],
      aloft:[...step.air.aloft],humidity:[...step.air.humidity],duration:step.air.duration,
      fallout:[...step.fallout],injection:[...step.injection],
    })),
    stations:s.stations.map(v=>({
      key:v.key,region:[v.region.x0,v.region.y0,v.region.x1,v.region.y1],start:v.start,end:v.end,
      phases:[...v.phases],value:v.value,sigma:v.sigma,minimum:v.minimum,
    })),
    controls:s.controls,options:s.options,
  };
}

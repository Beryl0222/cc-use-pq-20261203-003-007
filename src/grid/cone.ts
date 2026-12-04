/**
 * 范围请求的依赖锥。
 *
 * 给定要交付的道路格/时间窗（以及可选的整圈边界出流），反向找出每个时段真正
 * 需要计算的来源格。回溯同时穿过两种耦合：
 *   1. 平流：按相态几何路由的转置（geometricPredecessors），只依赖位移和网格，
 *      因此“当前为零、以后才经转换出现”的相态来源不会被跳过；
 *   2. 相态转换：同一格内三个相态互相转换，只要一个相态被需要，该格三相态都要算。
 *
 * 范围之外的初始量和入流仍按来源格读入；锥外格在本请求下被证明没有任何路径
 * 能到达交付目标，才保持未计算——这不是人工断开的内部边界。
 */
import { integer, list, need, object, rect, text, type Rect } from './mesh.js';
import { PHASES, geometricPredecessors, type PhaseMotion } from './transport.js';

export interface RoadWindow {
  key:string;
  start:number;
  end:number;
  region:Rect;
}

export interface ScopeRequest {
  /** 道路预警范围（可多片，互不相交或相交都允许）。 */
  roads:RoadWindow[];
  /** 是否向预报中心交付整圈边界的各相态出界量（全部时段）。 */
  boundary:boolean;
}

export function readScopeRequest(raw:unknown, steps:number):ScopeRequest {
  // 执行类字段（gradient/seed/strategy）由调用方另行解析，这里只取范围口径。
  const d=object(raw,['roads'],['boundary','gradient','seed','strategy']);
  return {roads:readRoads(d.roads,steps),
    boundary:d.boundary===undefined?true:Boolean(d.boundary)};
}

export function readRoads(raw:unknown, steps:number):RoadWindow[] {
  const seen=new Set<string>();
  return list(raw,'道路预警范围',1,64,(value)=>{
    const d=object(value,['key','start','end','region']);
    const key=text(d.key,'道路范围');
    need(!seen.has(key),'道路范围编号重复');
    seen.add(key);
    const start=integer(d.start,'道路窗起点',0,steps-1);
    return {key,start,end:integer(d.end,'道路窗终点',start+1,steps),region:rect(d.region)};
  });
}

export interface Cone {
  /** sources[t]：第 t 步参与平流的来源格（含起始量与入流来源）。 */
  sources:Uint8Array[];
  /** land[t]：第 t 步平流后落到的域内格，转换/沉积/站点读取发生在这里。 */
  land:Uint8Array[];
  /** 第 0 步来源格中需要读入初始量的格。 */
  needInitial:Uint8Array;
  /** 哪些时段没有任何可交付路径，可整体跳过。 */
  idle:boolean[];
  sourceCounts:number[];
  landCounts:number[];
  /** 所有道路窗在网格上覆盖的格。 */
  roadCells:Uint8Array;
  /** delivery[t][n]：第 t 步格 n 是否属于某道路交付窗。 */
  delivery:Uint8Array[];
}

function count(bits:ArrayLike<number>) {
  let n=0;
  for(let i=0;i<bits.length;i++) n+=bits[i];
  return n;
}

type ConeMesh = {
  size:number;
  at:(n:number)=>Rect;
  overlap:(box:Rect)=>Iterable<{n:number;intersection:number}>;
};

/**
 * 构造依赖锥。injectionMask 标记每步含非零入流的格，initialMask 标记起始量非零格。
 * 掩码只用于精确零认定与记账，不参与几何连通性。
 */
export function buildCone(
  mesh:ConeMesh,
  motions:PhaseMotion[],
  request:ScopeRequest,
  injectionMask:Uint8Array[], initialMask:Uint8Array,
):Cone {
  const cells=mesh.size;
  const steps=motions.length;
  const roadCells=new Uint8Array(cells);
  const delivery=Array.from({length:steps},()=>new Uint8Array(cells));
  for(const road of request.roads) {
    for(const {n} of mesh.overlap(road.region)) {
      roadCells[n]=1;
      for(let t=road.start;t<road.end;t++) delivery[t][n]=1;
    }
  }

  const sources=Array.from({length:steps},()=>new Uint8Array(cells));
  const land=Array.from({length:steps},()=>new Uint8Array(cells));
  // landPhase[t][n] / sourcePhase[t][n] 为位掩码：1=雨 2=湿雪 4=冻粒，7=三相态。
  const landPhase=Array.from({length:steps},()=>new Uint8Array(cells));
  const sourcePhase=Array.from({length:steps},()=>new Uint8Array(cells));
  const idle=new Array(steps).fill(true);

  for(let t=0;t<steps;t++) {
    if(request.boundary) {land[t].fill(1);landPhase[t].fill(7);idle[t]=false;}
    for(let n=0;n<cells;n++) if(delivery[t][n]) {
      land[t][n]=1; landPhase[t][n]|=7; idle[t]=false;
    }
  }

  for(let t=steps-1;t>=0;t--) {
    // 单步只发生一次平流，几何回溯恰好做一次转置；多步连通由外层 t-1 循环承担，
    // 不能在单步内把可达关系当成传递闭包，否则锥会错误地扩到全域。
    // 同格转换只耦合本格三相态，因此 land 格三相态都要。
    for(let p=0;p<PHASES;p++) {
      const preds=geometricPredecessors(mesh,motions[t],p,land[t]);
      for(let s=0;s<cells;s++) if(preds[s]) {
        sources[t][s]=1; sourcePhase[t][s]|=1<<p;
      }
    }
    for(let s=0;s<cells;s++) if(sources[t][s]) sourcePhase[t][s]=7;

    // 非零入流格：边界模式下任何入流都可能出界；否则只有锥内入流需要读入。
    for(let n=0;n<cells;n++) {
      if(injectionMask[t][n] && (request.boundary||sources[t][n])) {
        sources[t][n]=1; sourcePhase[t][n]=7; idle[t]=false;
      }
    }
    if(count(sources[t])>0) idle[t]=false;

    // 第 t 步起始状态来自第 t-1 步结束状态，把来源需求传为上一步 land 需求。
    if(t>0) for(let n=0;n<cells;n++) if(sources[t][n]) {
      land[t-1][n]=1; landPhase[t-1][n]|=sourcePhase[t][n]; idle[t-1]=false;
    }
  }

  const needInitial=new Uint8Array(cells);
  for(let n=0;n<cells;n++) needInitial[n]=sources[0][n]?1:0;
  void initialMask;

  return {sources,land,needInitial,idle,
    sourceCounts:sources.map(count),landCounts:land.map(count),roadCells,delivery};
}

/** 以面积重叠建立守恒输运稀疏表及其转置。 */
import { area, Mesh, need, translate } from './mesh.js';

export const PHASES = 3;
export const names = ['rain', 'wetSnow', 'ice'] as const;
export type PhaseName = typeof names[number];

export class CapacityError extends Error {}

export interface Motion {
  dx: Float64Array;
  dy: Float64Array;
}

/** 每个相态各自的位移场：雨、湿雪、冻粒在同一风场里可以走不同距离。 */
export interface PhaseMotion {
  dx: readonly [Float64Array, Float64Array, Float64Array];
  dy: readonly [Float64Array, Float64Array, Float64Array];
}

export function toPhaseMotion(motion: Motion | PhaseMotion): PhaseMotion {
  const first = motion.dx[0] as Float64Array | undefined;
  if (first instanceof Float64Array && motion.dx.length === PHASES) {
    return { dx: motion.dx as PhaseMotion['dx'], dy: motion.dy as PhaseMotion['dy'] };
  }
  const shared = motion as Motion;
  return { dx: [shared.dx, shared.dx.slice(), shared.dx.slice()],
    dy: [shared.dy, shared.dy.slice(), shared.dy.slice()] };
}

export function sharedPhaseMotion(motion: PhaseMotion): Motion | null {
  const [a, b, c] = motion.dx, [u, v, w] = motion.dy;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i] || a[i] !== c[i] || u[i] !== v[i] || u[i] !== w[i]) return null;
  }
  return { dx: a, dy: u };
}

export interface Image {
  mass: Float64Array;
  escape: Float64Array;
}

/** Route 与 PhaseRoute 共同满足的输运接口，前向和伴随的签名一致。 */
export interface TransportMap {
  readonly from:Mesh;
  readonly to:Mesh;
  readonly bytes:number;
  project(mass:Float64Array):Image;
  pullback(input:Float64Array, escaped:Float64Array):Float64Array;
}

export class Route implements TransportMap {
  readonly inbound: Float64Array;
  readonly bytes: number;
  readonly edges: number;
  constructor(readonly from: Mesh, readonly to: Mesh, private readonly offsets: Uint32Array,
    private readonly columns: Uint32Array, private readonly weights: Float64Array,
    readonly exterior: Float64Array) {
    this.edges=columns.length;
    this.bytes = offsets.byteLength + columns.byteLength + weights.byteLength + exterior.byteLength + 8*to.size;
    this.inbound = new Float64Array(to.size);
    for (let src=0;src<from.size;src++) {
      const size=area(from.at(src));
      for(let i=offsets[src]; i<offsets[src+1]; i++) {
        this.inbound[columns[i]] += size*weights[i];
      }
    }
  }

  entries(src: number) {
    need(Number.isInteger(src) && src>=0 && src<this.from.size, '来源格超界');
    const rows = [];
    for(let i=this.offsets[src];i<this.offsets[src+1];i++) {
      rows.push({to:this.columns[i], weight:this.weights[i]});
    }
    return rows;
  }

  project(mass: Float64Array): Image {
    need(mass.length === PHASES*this.from.size, '输运输入形状不符');
    const result = new Float64Array(PHASES*this.to.size);
    const escape = new Float64Array(PHASES);
    for (let src=0;src<this.from.size;src++) {
      const start=src*PHASES;
      for (let i=this.offsets[src];i<this.offsets[src+1];i++) {
        const dst=this.columns[i]*PHASES;
        for (let phase=0;phase<PHASES;phase++) result[dst+phase] += this.weights[i]*mass[start+phase];
      }
      for (let phase=0;phase<PHASES;phase++) escape[phase] += this.exterior[src]*mass[start+phase];
    }
    return {mass:result,escape};
  }

  /** 单相态的前向投影，供按相态位移的组合路由复用。 */
  projectPhase(phase:number, mass:Float64Array, result:Float64Array) {
    need(mass.length===this.from.size && result.length===this.to.size, '单相态输运形状不符');
    let escaped=0;
    for (let src=0;src<this.from.size;src++) {
      const value=mass[src];
      if(value===0) continue;
      for (let i=this.offsets[src];i<this.offsets[src+1];i++) {
        result[this.columns[i]] += this.weights[i]*value;
      }
      escaped += this.exterior[src]*value;
    }
    return escaped;
  }

  /** 单相态的转置，把目标伴随映回来源格。 */
  pullbackPhase(phase:number, target:Float64Array, escaped:number) {
    need(target.length===this.to.size, '单相态伴随形状不符');
    const result=new Float64Array(this.from.size);
    for (let src=0;src<this.from.size;src++) {
      let value=escaped*this.exterior[src];
      for (let i=this.offsets[src];i<this.offsets[src+1];i++) value += this.weights[i]*target[this.columns[i]];
      result[src]=value;
    }
    return result;
  }

  pullback(input: Float64Array, escaped: Float64Array):Float64Array {
    need(input.length === PHASES*this.to.size && escaped.length===PHASES, '输运伴随形状不符');
    const result = new Float64Array(PHASES*this.from.size);
    for (let src=0;src<this.from.size;src++) {
      const start=src*PHASES;
      for(let phase=0;phase<PHASES;phase++) result[start+phase] = escaped[phase]*this.exterior[src];
      for (let i=this.offsets[src];i<this.offsets[src+1];i++) {
        const dst=this.columns[i]*PHASES;
        for (let phase=0;phase<PHASES;phase++) result[start+phase] += this.weights[i]*input[dst+phase];
      }
    }
    return result;
  }
}

type Entry = { n:number; weight:number };
function *weights(source: Mesh, destination: Mesh, movement: Motion, i: number): Generator<Entry> {
  const original = source.at(i);
  const moved = translate(original,movement.dx[i],movement.dy[i]);
  const denominator = area(moved);
  need(denominator > 0, '平移丢失坐标精度');
  for (const {n,intersection} of destination.overlap(moved)) yield {n,weight:intersection/denominator};
}

export function routing(source: Mesh, destination: Mesh, movement: Motion, maxEdges: number) {
  need(movement.dx.length===source.size && movement.dy.length===source.size, '位移场形状不符');
  need(Number.isSafeInteger(maxEdges) && maxEdges >= 0 && maxEdges <= 20_000_000, '边数额度无效');
  const offsets = new Uint32Array(source.size+1);
  for(let k=0;k<source.size;k++) {
    let count=0;
    for (const _ of weights(source,destination,movement,k)) count++;
    const end=offsets[k]+count;
    if (end>maxEdges) throw new CapacityError('输运重叠数超过预算，未分配权重表');
    offsets[k+1]=end;
  }
  const columns=new Uint32Array(offsets[source.size]);
  const coefficients=new Float64Array(columns.length);
  const exterior=new Float64Array(source.size);
  for(let k=0;k<source.size;k++) {
    let inside=0;
    let cursor=offsets[k];
    for (const item of weights(source,destination,movement,k)) {
      columns[cursor]=item.n;
      coefficients[cursor++]=item.weight;
      inside+=item.weight;
    }
    if(inside>1) {
      need(inside < 1+1e-9, '重叠面积超过单格面积');
      for(let i=offsets[k];i<cursor;i++) coefficients[i]/=inside;
    }
    exterior[k]=Math.max(0,1-inside);
  }
  return new Route(source,destination,offsets,columns,coefficients,exterior);
}

export function still(mesh:Mesh):Motion {
  return {dx:new Float64Array(mesh.size),dy:new Float64Array(mesh.size)};
}

/**
 * 三个相态各自一条守恒路由。路由只由几何和位移决定，与当前水量无关，
 * 因此某相态此刻为零并不会让它的来源格被跳过——冷却后转换出来的冻粒仍走自己的位移。
 */
export class PhaseRoute implements TransportMap {
  readonly bytes:number;
  constructor(readonly routes:readonly Route[]) {
    need(routes.length===PHASES,'按相态路由须给出三条路径');
    const first=routes[0];
    need(routes.every(r=>r.from===first.from && r.to===first.to),'相态路由的网格不一致');
    this.bytes=routes.reduce((sum,r)=>sum+r.bytes,0);
  }

  get from() {return this.routes[0].from;}
  get to() {return this.routes[0].to;}

  project(mass:Float64Array):Image {
    need(mass.length===PHASES*this.from.size,'按相态输运输入形状不符');
    const result=new Float64Array(PHASES*this.to.size);
    const escape=new Float64Array(PHASES);
    for(let phase=0;phase<PHASES;phase++) {
      const slice=new Float64Array(this.from.size);
      for(let i=0;i<this.from.size;i++) slice[i]=mass[i*PHASES+phase];
      const out=new Float64Array(this.to.size);
      escape[phase]=this.routes[phase].projectPhase(phase,slice,out);
      for(let i=0;i<this.to.size;i++) result[i*PHASES+phase]=out[i];
    }
    return {mass:result,escape};
  }

  pullback(target: Float64Array, escaped: Float64Array):Float64Array {
    need(target.length===PHASES*this.to.size && escaped.length===PHASES,'按相态伴随形状不符');
    const result=new Float64Array(PHASES*this.from.size);
    for(let phase=0;phase<PHASES;phase++) {
      const slice=new Float64Array(this.to.size);
      for(let i=0;i<this.to.size;i++) slice[i]=target[i*PHASES+phase];
      const back=this.routes[phase].pullbackPhase(phase,slice,escaped[phase]);
      for(let i=0;i<this.from.size;i++) result[i*PHASES+phase]=back[i];
    }
    return result;
  }

  /** 某相态下，给定来源格能落到的目标格及权重（含出界权重 exterior）。 */
  entries(phase:number, src:number) {
    const route=this.routes[phase];
    return {inside:route.entries(src), exterior:route.exterior[src]};
  }
}

interface MaskedMotion extends Motion { active?:Uint8Array }

function maskedWeights(source:Mesh, destination:Mesh, movement:MaskedMotion, i:number):Generator<Entry> {
  if(movement.active && !movement.active[i]) {
    return (function*() {})();
  }
  return weights(source,destination,movement,i);
}

function maskedRouting(mesh:Mesh, motion:Motion, maxEdges:number, active?:Uint8Array) {
  const movement:MaskedMotion={dx:motion.dx,dy:motion.dy,active};
  const offsets=new Uint32Array(mesh.size+1);
  for(let k=0;k<mesh.size;k++) {
    let count=0;
    for(const _ of maskedWeights(mesh,mesh,movement,k)) count++;
    const end=offsets[k]+count;
    if(end>maxEdges) throw new CapacityError('输运重叠数超过预算，未分配权重表');
    offsets[k+1]=end;
  }
  const columns=new Uint32Array(offsets[mesh.size]);
  const coefficients=new Float64Array(columns.length);
  const exterior=new Float64Array(mesh.size);
  for(let k=0;k<mesh.size;k++) {
    if(active && !active[k]) {exterior[k]=0;continue;}
    let inside=0;
    let cursor=offsets[k];
    for(const item of maskedWeights(mesh,mesh,movement,k)) {
      columns[cursor]=item.n;
      coefficients[cursor++]=item.weight;
      inside+=item.weight;
    }
    if(inside>1) {
      need(inside<1+1e-9,'重叠面积超过单格面积');
      for(let i=offsets[k];i<cursor;i++) coefficients[i]/=inside;
    }
    exterior[k]=Math.max(0,1-inside);
  }
  return new Route(mesh,mesh,offsets,columns,coefficients,exterior);
}

/**
 * 建立按相态的组合路由。active 给定时只为活动来源格分配权重边，
 * 非活动格保持零边零出界（它们在本次范围内已被证明无水可走）。
 */
export function phaseRouting(mesh:Mesh, motion:PhaseMotion, maxEdges:number, active?:Uint8Array):PhaseRoute {
  for(const array of [...motion.dx,...motion.dy]) {
    need(array.length===mesh.size,'相态位移场形状不符');
  }
  need(Number.isSafeInteger(maxEdges) && maxEdges>=0 && maxEdges<=20_000_000,'边数额度无效');
  const routes:Route[]=[];
  let used=0;
  for(let phase=0;phase<PHASES;phase++) {
    const cap=maxEdges-used;
    const route=maskedRouting(mesh,{dx:motion.dx[phase],dy:motion.dy[phase]},cap,active);
    routes.push(route);
    used += route.edges;
  }
  return new PhaseRoute(routes);
}

export function edgeCount(route:Route) {
  return route.edges;
}

type GeometryMesh = {
  size:number;
  at:(n:number)=>{x0:number;y0:number;x1:number;y1:number};
  overlap:(box:{x0:number;y0:number;x1:number;y1:number})=>
    Iterable<{n:number;intersection:number}>;
};

/**
 * 纯几何回溯：在指定相态位移下，哪些来源格平移后与目标格集合有正面积重叠。
 * 不依赖任何水量字段，保证“现在为零、以后才转换出来”的来源不会被漏掉。
 */
export function geometricPredecessors(mesh:GeometryMesh, motion:PhaseMotion, phase:number, targets:Uint8Array):Uint8Array {
  const sources=new Uint8Array(mesh.size);
  const dx=motion.dx[phase], dy=motion.dy[phase];
  for(let src=0;src<mesh.size;src++) {
    const moved=translate(mesh.at(src),dx[src],dy[src]);
    for(const {n} of mesh.overlap(moved)) {
      if(targets[n]) {sources[src]=1;break;}
    }
  }
  return sources;
}

/** 正向几何：活动来源格平移后能到达的域内目标格。 */
export function geometricDestinations(mesh:GeometryMesh, motion:PhaseMotion, phase:number, sources:Uint8Array):Uint8Array {
  const targets=new Uint8Array(mesh.size);
  const dx=motion.dx[phase], dy=motion.dy[phase];
  for(let src=0;src<mesh.size;src++) {
    if(!sources[src]) continue;
    const moved=translate(mesh.at(src),dx[src],dy[src]);
    for(const {n} of mesh.overlap(moved)) targets[n]=1;
  }
  return targets;
}

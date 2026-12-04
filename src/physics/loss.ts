/** 区分沉积的降水和仍在移动的相态质量。 */
import { need } from '../grid/mesh.js';
import { PHASES } from '../grid/transport.js';

export interface Partition { airborne:Float64Array; deposited:Float64Array }
export interface PartitionAdjoint { airborne:Float64Array; deposited:Float64Array }

export class Settling {
  constructor(readonly intensity:Float64Array,readonly duration:number) {}

  forward(source:Float64Array):Partition {
    need(source.length===this.intensity.length&&source.length%PHASES===0,'沉积场形状错误');
    const airborne = new Float64Array(source.length);
    const deposited = new Float64Array(source.length);
    const active=Array.from({length:source.length},(_,i)=>i);
    this.forwardActive(source,airborne,deposited,active);
    return {airborne,deposited};
  }

  /** 锥内沉积：只分离活动分量索引（分量级，非格级）。 */
  forwardActive(source:Float64Array, airborne:Float64Array, deposited:Float64Array,
    active:ArrayLike<number>) {
    need(source.length===this.intensity.length&&airborne.length===source.length
      &&deposited.length===source.length,'沉积场形状错误');
    for(let a=0;a<active.length;a++) {
      const j=active[a];
      deposited[j]=source[j]*-Math.expm1(-this.intensity[j]*this.duration);
      airborne[j]=source[j]-deposited[j];
    }
  }

  backward(source:Float64Array, input:PartitionAdjoint) {
    const airborne=input.airborne,deposited=input.deposited;
    need(airborne.length===source.length&&deposited.length===source.length,'沉积伴随形状错误');
    const mass=new Float64Array(source.length);
    const intensity=new Float64Array(source.length);
    const active=Array.from({length:source.length},(_,i)=>i);
    this.backwardActive(source,airborne,deposited,mass,intensity,active);
    return {mass,intensity};
  }

  backwardActive(source:Float64Array, airborne:Float64Array, deposited:Float64Array,
    mass:Float64Array, intensity:Float64Array, active:ArrayLike<number>) {
    need(airborne.length===source.length&&deposited.length===source.length
      &&mass.length===source.length&&intensity.length===source.length,'沉积伴随形状错误');
    for(let a=0;a<active.length;a++) {
      const j=active[a];
      const remaining=Math.exp(-this.intensity[j]*this.duration);
      mass[j]=remaining*airborne[j]-Math.expm1(-this.intensity[j]*this.duration)*deposited[j];
      intensity[j]=source[j]*remaining*this.duration*(deposited[j]-airborne[j]);
    }
  }
}

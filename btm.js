class BTMOptimizer {
  constructor(tfInstance, config = {}) {
    this.tf = tfInstance;
    this.lr = config.lr || 0.01;
    this.mass = config.mass || 0.94;
    this.kick = config.kick || 2.8;
    this.warmupSteps = config.warmupSteps || 100;
    this.weightDecay = config.weightDecay || 0.00003;
    this.stepCount = 0;
    this.moments = new Map();
    this.prevSigns = new Map();
  }

  minimize(lossFn, returnCost = false, varList = null) {
    const tf = this.tf;
    let lossValue = null;

    tf.tidy(() => {
      const { value, grads } = tf.variableGrads(lossFn, varList);
      if (returnCost) lossValue = tf.keep(value);

      const phaseScale = this.stepCount < this.warmupSteps
        ? this.kick * (1 - (this.stepCount / this.warmupSteps) * 0.45)
        : Math.max(0.12, (this.kick * 0.5) / (1 + (this.stepCount - this.warmupSteps) * 0.008));

      const lrBase = this.lr * 0.22 * phaseScale;
      const oneMinusMass = 1 - this.mass;

      Object.keys(grads).forEach((name) => {
        const g = grads[name];
        const v = tf.engine().registeredVariables[name];
        if (!v || !g) return;

        if (!this.moments.has(name)) {
          this.moments.set(name, tf.variable(tf.zerosLike(v), false));
          this.prevSigns.set(name, tf.variable(tf.zerosLike(v), false));
        }

        const m = this.moments.get(name);
        const ps = this.prevSigns.get(name);

        const nextM = tf.add(tf.mul(this.mass, m), tf.mul(oneMinusMass, g));
        const thrust = tf.add(tf.mul(0.65, nextM), tf.mul(0.35, g));
        const curSign = tf.sign(thrust);

        const sameDir = tf.mul(curSign, ps);
        const adaptiveBoost = tf.add(0.90, tf.mul(0.45, sameDir));
        const stepDelta = tf.mul(lrBase, tf.mul(curSign, adaptiveBoost));

        const decayedV = tf.mul(1 - this.weightDecay, v);
        v.assign(tf.sub(decayedV, stepDelta));
        m.assign(nextM);
        ps.assign(curSign);
      });
    });

    this.stepCount++;
    return lossValue;
  }

  dispose() {
    this.moments.forEach((t) => t.dispose());
    this.prevSigns.forEach((t) => t.dispose());
    this.moments.clear();
    this.prevSigns.clear();
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { BTMOptimizer };
}
if (typeof window !== "undefined") {
  window.BTMOptimizer = BTMOptimizer;
}

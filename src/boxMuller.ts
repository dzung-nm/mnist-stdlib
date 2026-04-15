// Box-Muller transform to generate a random number from a standard normal distribution
export function boxMullerRandom(): number {
  let u = 0,
    v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// --- Demo ---

if (import.meta.main) {
  const samples = Array.from({ length: 10 }, () => boxMullerRandom());
  console.log('10 random samples from standard normal distribution:');
  console.log(samples);
}

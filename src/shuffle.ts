// This is a implementation of the Fisher-Yates shuffle
export function shuffled<T>(arr: T[]): T[] {
  const result = arr.slice();
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

// --- Demo ---

if (import.meta.main) {
  const arr = [1, 2, 3, 4, 5];
  console.log('Original array:', arr);
  console.log('Shuffled array:', shuffled(arr));
}

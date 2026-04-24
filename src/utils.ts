/**
 * Input: A string message to be colored.
 * Output: detect and format numbers in the message with yellow color for better visibility in the console.
 */
export function coloredLabel(msg: string): string {
    return msg.replace(/(\d+(\.\d+)?%?)/g, (match) => `\x1b[33m${match}\x1b[0m`);
}

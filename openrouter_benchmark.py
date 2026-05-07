"""
OpenRouter SOTA Analyzer
Author: hoshimi-tsukasa
Description: LLMのパフォーマンス計測を行い、結果をセッション開始時の日時付きで個別保存するツール。
"""

import time
import os
import statistics
import re
from dotenv import load_dotenv
from openai import OpenAI

# .envファイルから環境変数を読み込む
load_dotenv()

class OpenRouterBenchmark:
    def __init__(self, trials=2):
        """
        OpenRouterのパフォーマンスを分析するクラス
        :param trials: 各モデルを試行する回数
        """
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.trials = trials
        if not self.api_key:
            raise ValueError("Error: OPENROUTER_API_KEY が .env ファイルに見つかりません。")
        
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
        )

    def measure_model(self, model_id, system_prompt, user_prompt):
        """
        特定のモデルに対して計測を実行
        """
        print(f"\n[計測対象] {model_id}")
        trial_results = []
        last_generated_text = ""

        for i in range(self.trials):
            print(f"  試行 {i+1}/{self.trials}...", end="\r")
            res, text = self._single_request(model_id, system_prompt, user_prompt)
            if res:
                trial_results.append(res)
                last_generated_text = text # 最後の試行の回答を保持
            time.sleep(2)

        if not trial_results:
            return None

        return {
            "model": model_id,
            "avg_ttft": statistics.mean([r["ttft"] for r in trial_results]),
            "avg_tps": statistics.mean([r["tps"] for r in trial_results]),
            "avg_total": statistics.mean([r["total"] for r in trial_results]),
            "avg_chars": statistics.mean([r["char_count"] for r in trial_results]),
            "success_rate": len(trial_results) / self.trials * 100,
            "response_text": last_generated_text
        }

    def _single_request(self, model_id, system_prompt, user_prompt):
        """
        1回のリクエストを実行（ストリーミング形式）
        """
        start_time = time.time()
        first_token_time = None
        generated_text = ""
        
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.client.chat.completions.create(
                model=model_id,
                messages=messages,
                stream=True,
                timeout=60
            )

            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if first_token_time is None and content:
                    first_token_time = time.time()
                if content:
                    generated_text += content

            end_time = time.time()
            
            if not generated_text:
                return None, ""

            total_duration = end_time - start_time
            ttft = (first_token_time - start_time) if first_token_time else total_duration
            gen_duration = (end_time - first_token_time) if first_token_time else total_duration
            
            char_count = len(generated_text)
            # 文字数ベースのTPS（Tokens Per Second相当）
            # gen_durationが極端に短い場合（一括出力など）は非常に高い値になる
            tps = char_count / gen_duration if gen_duration > 0.0001 else char_count
            
            return {
                "ttft": ttft, 
                "tps": tps, 
                "total": total_duration, 
                "char_count": char_count
            }, generated_text
        except Exception:
            return None, ""

def load_text_file(filepath, default_text=""):
    """ファイルを読み込み、存在しない場合はデフォルト値を返す"""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read().strip()
    return default_text

def save_result_to_file(stats, system_prompt, user_prompt, timestamp):
    """計測結果をセッション開始日時付きのテキストファイルに保存する"""
    output_dir = "results"
    
    # フォルダが存在しない場合の対策
    if not os.path.isdir(output_dir):
        if os.path.exists(output_dir):
            os.remove(output_dir)
        os.makedirs(output_dir, exist_ok=True)
    
    # ファイル名に使用できない文字を置換
    safe_model_name = re.sub(r'[\\/:*?"<>|]', '_', stats['model'])
    filename = os.path.join(output_dir, f"{timestamp}_{safe_model_name}.txt")
    
    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"=== Benchmark Result: {stats['model']} ===\n")
            f.write(f"Benchmark Session: {timestamp}\n")
            f.write(f"Save Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 50 + "\n")
            f.write(f"Average TTFT: {stats['avg_ttft']:.2f} s\n")
            f.write(f"Average TPS:  {stats['avg_tps']:.2f} chars/s\n")
            f.write(f"Average Chars: {stats['avg_chars']:.1f} chars\n")
            f.write(f"Average Total Duration: {stats['avg_total']:.2f} s\n")
            f.write(f"Success Rate: {stats['success_rate']:.1f}%\n")
            f.write("-" * 50 + "\n")
            f.write(f"System Prompt:\n{system_prompt}\n\n")
            f.write(f"User Prompt:\n{user_prompt}\n")
            f.write("-" * 50 + "\n")
            f.write(f"Model Response:\n{stats['response_text']}\n")
            f.write("-" * 50 + "\n")
    except Exception as e:
        print(f"Error saving file {filename}: {e}")
        return None
    
    return filename

def main():
    # ファイルパスの定義
    SYSTEM_PROMPT_FILE = "system_prompt.txt"
    USER_PROMPT_FILE = "user_prompt.txt"
    MODELS_FILE = "models.txt"
    
    # プログラム開始時のタイムスタンプを固定（セッションIDとして利用）
    session_timestamp = time.strftime('%Y%m%d_%H%M%S')
    
    # 外部ファイルからプロンプトをロード
    system_prompt = load_text_file(SYSTEM_PROMPT_FILE, "You are a helpful assistant.")
    user_prompt = load_text_file(USER_PROMPT_FILE, "Hello! Please introduce yourself.")
    
    if not os.path.exists(MODELS_FILE):
        print(f"Error: {MODELS_FILE} が見つかりません。")
        return

    with open(MODELS_FILE, "r", encoding="utf-8") as f:
        models = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    if not models:
        print("計測対象のモデルがリストにありません。")
        return

    # 計測開始
    benchmark = OpenRouterBenchmark(trials=2)
    final_results = []

    print("=== OpenRouter Advanced SOTA Analyzer ===")
    print(f"Session ID:    {session_timestamp}")
    print(f"System Prompt: {system_prompt[:40]}...")
    print(f"User Prompt:   {user_prompt[:40]}...")
    print(f"Total Models:  {len(models)} / Trials: {benchmark.trials}")
    
    for model_id in models:
        stats = benchmark.measure_model(model_id, system_prompt, user_prompt)
        if stats:
            final_results.append(stats)
            file_path = save_result_to_file(stats, system_prompt, user_prompt, session_timestamp)
            if file_path:
                print(f"  完了: {file_path}")

    # TPS（速度）順にソートしてサマリーを表示
    final_results.sort(key=lambda x: x["avg_tps"], reverse=True)

    print("\n" + "="*110)
    print(f"{'Model ID':<45} | {'TTFT(s)':<10} | {'TPS(c/s)':<12} | {'Chars':<8} | {'Total(s)':<10}")
    print("-" * 110)
    
    for r in final_results:
        print(f"{r['model']:<45} | {r['avg_ttft']:>9.2f} | {r['avg_tps']:>12.2f} | {r['avg_chars']:>8.1f} | {r['avg_total']:>9.2f}")
    
    print("="*110)

if __name__ == "__main__":
    main()
import time
import os
import statistics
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
        特定のモデルに対してシステムプロンプトとユーザープロンプトを使用して計測
        """
        print(f"\n[計測対象] {model_id}")
        trial_results = []

        for i in range(self.trials):
            print(f"  試行 {i+1}/{self.trials}...", end="\r")
            res = self._single_request(model_id, system_prompt, user_prompt)
            if res:
                trial_results.append(res)
            time.sleep(2)  # API負荷軽減のための待機

        if not trial_results:
            return None

        return {
            "model": model_id,
            "avg_ttft": statistics.mean([r["ttft"] for r in trial_results]),
            "avg_tps": statistics.mean([r["tps"] for r in trial_results]),
            "avg_total": statistics.mean([r["total"] for r in trial_results]),
            "success_rate": len(trial_results) / self.trials * 100
        }

    def _single_request(self, model_id, system_prompt, user_prompt):
        """
        1回のリクエストを実行（システムプロンプト対応）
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
                return None

            total_duration = end_time - start_time
            ttft = (first_token_time - start_time) if first_token_time else total_duration
            gen_duration = (end_time - first_token_time) if first_token_time else total_duration
            
            tps = len(generated_text) / gen_duration if gen_duration > 0 else 0
            
            return {"ttft": ttft, "tps": tps, "total": total_duration}
        except Exception:
            return None

def load_text_file(filepath, default_text=""):
    """ファイルを読み込み、存在しない場合はデフォルト値を返す"""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read().strip()
    return default_text

def main():
    # ファイルからの読み込み設定
    SYSTEM_PROMPT_FILE = "system_prompt.txt"
    MODELS_FILE = "models.txt"
    
    # ユーザープロンプト（ここも外部ファイルにしたい場合は同様の関数で読み込めます）
    USER_PROMPT = "Grok-1とLlama-3のアーキテクチャの利点を比較し、速度と推論効率について300文字程度で論じてください。"

    # 各種読み込み
    system_prompt = load_text_file(SYSTEM_PROMPT_FILE, "You are a helpful assistant.")
    
    if not os.path.exists(MODELS_FILE):
        print(f"Error: {MODELS_FILE} が見つかりません。")
        return

    with open(MODELS_FILE, "r", encoding="utf-8") as f:
        models = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    if not models:
        print("計測対象のモデルがリストにありません。")
        return

    # インスタンス生成
    benchmark = OpenRouterBenchmark(trials=2)
    final_results = []

    print("=== OpenRouter Advanced SOTA Analyzer ===")
    print(f"System Prompt: {system_prompt[:50]}...")
    print(f"User Prompt: {USER_PROMPT[:50]}...")
    print(f"Total Models: {len(models)} / Trials: {benchmark.trials}")
    
    for model_id in models:
        stats = benchmark.measure_model(model_id, system_prompt, USER_PROMPT)
        if stats:
            final_results.append(stats)
            print(f"  完了: 平均 TTFT {stats['avg_ttft']:.2f}s, 平均 TPS {stats['avg_tps']:.2f} c/s")

    # TPS順にソート
    final_results.sort(key=lambda x: x["avg_tps"], reverse=True)

    print("\n" + "="*95)
    print(f"{'Model ID (80B+)':<45} | {'TTFT(s)':<10} | {'TPS(c/s)':<10} | {'Total(s)':<10}")
    print("-" * 95)
    
    for r in final_results:
        print(f"{r['model']:<45} | {r['avg_ttft']:>9.2f} | {r['avg_tps']:>10.2f} | {r['avg_total']:>9.2f}")
    
    print("="*95)

if __name__ == "__main__":
    main()

"""CodeReview Agent 运行入口

使用方法：
    python -m codereview_agent.example
"""

from dotenv import load_dotenv
from codereview_agent.pattern import CodeReviewPattern

load_dotenv()

# 这是一段故意写得有问题的测试代码
TEST_CODE = """
import os

def get_user(user_id):
    password = "admin123"
    query = "SELECT * FROM users WHERE id = " + user_id
    result = db.execute(query)
    return result

def divide(a, b):
    return a / b

def process_list(data):
    for i in range(len(data)):
        print(data[i])
"""

def main():
    print("=" * 60)
    print("CodeReview Agent 启动中...")
    print("=" * 60)

    pattern = CodeReviewPattern()

    result = pattern.run(
        code=TEST_CODE,
        language="python"
    )

    print("\n" + "=" * 60)
    print("审查完成！评分：", result["review_score"], "/ 10")
    print("=" * 60)
    print(result["final_report"])

if __name__ == "__main__":
    main()
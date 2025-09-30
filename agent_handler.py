"""
Retrieval & Agents 統合モジュール
RetrievalとPython REPLツールを統合したエージェントを実装
"""
from typing import List, Optional, Dict, Any
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
import sys
from io import StringIO


class SimplePythonREPL:
    """シンプルなPython実行ツール"""

    def run(self, code: str) -> str:
        """Pythonコードを実行して結果を返す"""
        old_stdout = sys.stdout
        sys.stdout = StringIO()

        try:
            exec(code, {"__builtins__": __builtins__})
            output = sys.stdout.getvalue()
            return output if output else "実行完了（出力なし）"
        except Exception as e:
            return f"エラー: {str(e)}"
        finally:
            sys.stdout = old_stdout


class AgentHandler:
    """RetrievalとAgentsを統合するクラス"""

    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.0):
        self.model_name = model_name
        self.temperature = temperature
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        self.vector_store: Optional[FAISS] = None
        self.tools: List[Tool] = []
        self.agent_executor: Optional[AgentExecutor] = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

    def set_vector_store(self, vector_store: FAISS):
        """ベクトルストアを設定し、Retrievalツールを作成"""
        self.vector_store = vector_store

        # RetrievalQAチェーンを作成
        retrieval_qa = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True
        )

        # RetrievalツールをToolとして登録
        retrieval_tool = Tool(
            name="DocumentSearch",
            func=lambda q: retrieval_qa({"query": q}),
            description=(
                "社内ドキュメント、規約、PDF、テキストファイルから情報を検索するツール。"
                "質問に対して関連するドキュメントを検索し、根拠となる情報を提供します。"
                "入力: 検索したい質問文"
            )
        )

        self.tools.append(retrieval_tool)

    def add_python_repl_tool(self):
        """Python REPLツールを追加"""
        python_repl = SimplePythonREPL()

        python_tool = Tool(
            name="PythonREPL",
            func=python_repl.run,
            description=(
                "Pythonコードを実行するツール。数値計算、データ処理などに使用できます。"
                "入力: 実行するPythonコード"
            )
        )

        self.tools.append(python_tool)

    def create_agent(self):
        """OpenAI Function Calling Agentを作成"""
        if not self.tools:
            raise ValueError("ツールが設定されていません。set_vector_store()などでツールを追加してください。")

        # プロンプトテンプレートを作成
        prompt = ChatPromptTemplate.from_messages([
            ("system", """あなたは親切なアシスタントです。
ユーザーの質問に答えるために、適切なツールを選択して使用してください。

利用可能なツール:
- DocumentSearch: 社内ドキュメントから情報を検索
- PythonREPL: Python計算やコード実行

質問の内容に応じて、最適なツールを選んでください。
ドキュメント検索が必要な場合はDocumentSearchを、
計算やデータ処理が必要な場合はPythonREPLを使用してください。"""),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        # エージェントを作成
        agent = create_openai_tools_agent(self.llm, self.tools, prompt)

        # エージェント実行者を作成
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            memory=self.memory,
            return_intermediate_steps=True,
            handle_parsing_errors=True
        )

    def run(self, query: str) -> Dict[str, Any]:
        """
        クエリを実行してエージェントから回答を取得

        Args:
            query: ユーザーからの質問

        Returns:
            出力辞書（output, intermediate_steps含む）
        """
        if self.agent_executor is None:
            raise ValueError("エージェントが初期化されていません。create_agent()を実行してください。")

        result = self.agent_executor.invoke({"input": query})
        return result

    def get_retrieval_result(self, query: str) -> Dict[str, Any]:
        """
        Retrievalツールを直接使用してドキュメント検索結果を取得

        Args:
            query: 検索クエリ

        Returns:
            結果辞書（result, source_documents含む）
        """
        if self.vector_store is None:
            raise ValueError("ベクトルストアが設定されていません。")

        retrieval_qa = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True
        )

        result = retrieval_qa({"query": query})
        return result
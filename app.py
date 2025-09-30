"""
Streamlit アプリケーション
FAQ Agent - ドキュメント検索 & エージェントチャット
"""
import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from document_processor import DocumentProcessor
from agent_handler import AgentHandler

# 環境変数を読み込み
load_dotenv()

# ページ設定
st.set_page_config(
    page_title="FAQ Agent",
    page_icon="🤖",
    layout="wide"
)

# セッション状態の初期化
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "agent_handler" not in st.session_state:
    st.session_state.agent_handler = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files_list" not in st.session_state:
    st.session_state.uploaded_files_list = []


def main():
    st.title("🤖 FAQ Agent")
    st.markdown("**ドキュメント検索 & エージェントチャット**")

    # サイドバー: ドキュメント管理
    with st.sidebar:
        st.header("📁 ドキュメント管理")

        # ファイルアップロード
        uploaded_files = st.file_uploader(
            "PDF/TXT/CSVファイルをアップロード",
            type=["pdf", "txt", "csv"],
            accept_multiple_files=True
        )

        if uploaded_files:
            st.write(f"**{len(uploaded_files)}個のファイルを選択中**")

            # インデックス作成ボタン
            if st.button("📊 インデックス作成", type="primary"):
                with st.spinner("ドキュメントを処理中..."):
                    try:
                        # 一時ファイルに保存
                        temp_files = []
                        for uploaded_file in uploaded_files:
                            with tempfile.NamedTemporaryFile(
                                delete=False,
                                suffix=os.path.splitext(uploaded_file.name)[1]
                            ) as tmp_file:
                                tmp_file.write(uploaded_file.read())
                                temp_files.append(tmp_file.name)

                        # ドキュメント処理
                        processor = DocumentProcessor()
                        vector_store = processor.process_files(temp_files)

                        # セッション状態に保存
                        st.session_state.vector_store = vector_store
                        st.session_state.uploaded_files_list = [f.name for f in uploaded_files]

                        # エージェントハンドラーを初期化
                        agent_handler = AgentHandler()
                        agent_handler.set_vector_store(vector_store)
                        agent_handler.add_python_repl_tool()
                        agent_handler.create_agent()
                        st.session_state.agent_handler = agent_handler

                        # 一時ファイルを削除
                        for tmp_file in temp_files:
                            os.unlink(tmp_file)

                        st.success("✅ インデックス作成完了!")
                    except Exception as e:
                        st.error(f"❌ エラー: {str(e)}")

        # アップロード済みファイル一覧
        if st.session_state.uploaded_files_list:
            st.write("**インデックス済みファイル:**")
            for filename in st.session_state.uploaded_files_list:
                st.write(f"- {filename}")

        st.divider()

        # モード選択
        st.header("🔧 動作モード")
        mode = st.radio(
            "選択してください:",
            ["Agent モード (自動選択)", "Retrieval のみ"],
            help="Agentモードでは、質問内容に応じて適切なツール（ドキュメント検索/計算）を自動選択します"
        )
        st.session_state.mode = mode

    # メインエリア: チャット画面
    st.header("💬 チャット")

    # チャット履歴を表示
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

                # ソースドキュメントを表示
                if "sources" in message and message["sources"]:
                    with st.expander("📄 参照ドキュメント"):
                        for i, doc in enumerate(message["sources"], 1):
                            st.write(f"**[{i}] {doc.metadata.get('source', 'Unknown')}**")
                            st.write(doc.page_content[:300] + "...")
                            st.divider()

                # 中間ステップ（ツール実行ログ）を表示
                if "intermediate_steps" in message and message["intermediate_steps"]:
                    with st.expander("🔍 ツール実行ログ"):
                        for step in message["intermediate_steps"]:
                            tool_name = step[0].tool
                            tool_input = step[0].tool_input
                            tool_output = step[1]
                            st.write(f"**ツール**: `{tool_name}`")
                            st.write(f"**入力**: {tool_input}")
                            st.write(f"**出力**: {str(tool_output)[:500]}...")
                            st.divider()

    # ユーザー入力
    user_input = st.chat_input("質問を入力してください...")

    if user_input:
        # ベクトルストアが初期化されているか確認
        if st.session_state.vector_store is None:
            st.warning("⚠️ まずドキュメントをアップロードしてインデックスを作成してください。")
            return

        # ユーザーメッセージを履歴に追加
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input
        })

        # 回答を生成
        with st.spinner("考え中..."):
            try:
                agent_handler = st.session_state.agent_handler

                if st.session_state.mode == "Agent モード (自動選択)":
                    # Agentモード
                    result = agent_handler.run(user_input)
                    answer = result.get("output", "回答を生成できませんでした。")
                    intermediate_steps = result.get("intermediate_steps", [])

                    # アシスタントメッセージを履歴に追加
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "intermediate_steps": intermediate_steps
                    })
                else:
                    # Retrievalのみモード
                    result = agent_handler.get_retrieval_result(user_input)
                    answer = result.get("result", "回答を生成できませんでした。")
                    sources = result.get("source_documents", [])

                    # アシスタントメッセージを履歴に追加
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                # 画面を更新
                st.rerun()

            except Exception as e:
                st.error(f"❌ エラー: {str(e)}")


if __name__ == "__main__":
    main()
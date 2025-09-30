1. 背景・目的

企業内の PDF/TXT/CSV ドキュメントを効率的に検索・活用するニーズがある。

LLM 単体では「根拠のない回答（ハルシネーション）」が発生するため、Retrieval によるナレッジベース検索を導入する。

さらに、Agents を利用し「検索だけでなく外部ツールやコード実行」を自律的に切り替え、汎用性を高める。

面談・アピール用として、最小限の構成で Streamlit フロントエンドを実装し、技術的理解と応用力を示すことを目的とする。

2. 対象ユーザー

社内ナレッジ検索を必要とするビジネスユーザー

技術 PoC を確認したいエンジニア/マネージャー

（面談用デモでは）面接官に対して「Retrieval と Agents の実装経験」を伝えることが主目的

3. 機能要件
3.1 ドキュメント管理

[入力] PDF/TXT/CSV ファイルをアップロード可能

[処理] 文書を分割（RecursiveCharacterTextSplitter）し、Embedding（OpenAIEmbeddings）を作成

[保存] FAISS によりベクトルDBを構築

3.2 Retrieval 検索

ユーザーの質問を入力 → Retrieval（ベクトルDB検索）で関連ドキュメントを取得

LLM が回答を生成する際に、根拠（source documents）を表示

3.3 Agents 機能

Retrieval を「Tool」として登録

追加のツール例：

Python REPL（簡易計算）

Web 検索（オプション）

Agent が質問内容に応じて「Retrieval / 計算 / Web検索」などを切り替えて利用

3.4 UI（Streamlit）

画面1：ドキュメント管理

ファイルアップロード欄

「インデックス作成」ボタン

画面2：チャット画面

ユーザー入力欄

回答エリア（テキスト）

引用元ドキュメント一覧

Agent が利用した「ツール実行ログ」を表示

3.5 会話履歴

セッションごとに履歴を保持し、ConversationalRetrievalChain に渡すことで、前後関係を考慮した応答を可能にする。

4. 非機能要件

フロントエンド：Streamlit

バックエンド処理：LangChain（RetrievalChain + AgentExecutor）

モデル：OpenAI ChatGPT API (gpt-4o-mini など)

埋め込みモデル：OpenAIEmbeddings

ベクトルDB：FAISS（インメモリ、PoC 用途のため永続化は不要）

利用環境：Colab または ローカルPC (Python 3.10+)

5. 拡張性

ベクトルDBを Pinecone / Weaviate 等に変更可能

エージェントに外部API（例：Google検索、社内DBクエリ）を追加可能

会話履歴をDBに保存し、後から再利用可能

6. 成果物イメージ

面談アピール時に見せられる最小アプリ

PDFをアップロード → 「社内規約の休日ルールは？」と質問 → ドキュメント根拠つきで回答

「5の階乗を計算して」と入力 → Agent が Python ツールを呼び出し計算結果を返却

ツール利用ログで「Retrieval を使ったか / 計算を使ったか」を確認可能
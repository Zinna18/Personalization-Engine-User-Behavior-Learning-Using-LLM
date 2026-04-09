<div style="font-family: 'Gill Sans', 'Gill Sans MT', Calibri, 'Trebuchet MS', sans-serif; line-height: 1.6; color: #333; max-width: 900px; margin: auto; padding: 20px;">

<h1 style="color: #2c3e50; font-weight: 600; border-bottom: 2px solid #e1efff; padding-bottom: 10px;">
  🧠 NLP Pipeline with Semantic Memory
</h1>

<p style="font-size: 1.1em; color: #555;">
  This project is an advanced NLP pipeline that extracts intent and entities using a Large Language Model (LLM), and is now natively augmented with a <b>Semantic Memory Layer</b> utilizing a Vector Database.
</p>

<hr style="border: 0; height: 1px; background-image: linear-gradient(to right, rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.1), rgba(0, 0, 0, 0)); margin: 30px 0;">

<h2 style="color: #34495e; font-weight: 500;">✨ Core Features</h2>
<ol style="background-color: #f8fbff; padding: 15px 35px; border-radius: 10px; border-left: 5px solid #a3cffa;">
  <li style="margin-bottom: 10px;"><b>Universal Intent & Entity Extraction</b>: Leverages Groq's LLM to generate precise, structured (JSON) responses to any user query without relying on inflexible rule-based pipelines.</li>
  <li><b>Semantic Memory</b>: Employs <code>ChromaDB</code> and <code>sentence-transformers</code> to remember past interactions. Contextually similar past inputs are utilized to guide the LLM when answering subsequent queries, giving it a <i>"long-term memory."</i></li>
</ol>

<h2 style="color: #34495e; font-weight: 500;">📚 Core Concepts Implemented</h2>

<div style="background-color: #ffffff; padding: 15px; border: 1px solid #eaeaea; border-radius: 8px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.02);">
  <h3 style="margin-top: 0; color: #4aa3df;">🔹 What are Embeddings?</h3>
  <p>Embeddings are numerical, high-dimensional vector representations of text. By passing a user's text through an embedding model (like <code>all-MiniLM-L6-v2</code>), the text is converted into an array of floats. The mathematical distance between vectors expresses the semantic similarity of the texts they represent.</p>
</div>

<div style="background-color: #ffffff; padding: 15px; border: 1px solid #eaeaea; border-radius: 8px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.02);">
  <h3 style="margin-top: 0; color: #4aa3df;">🔹 What is a Vector Database?</h3>
  <p>A vector database is optimized for storing and querying embeddings (vectors). Unlike a traditional relational database (which searches for exact text strings), a vector DB performs similarity search (e.g., K-Nearest Neighbors) to find vectors mathematically clustered near a query vector. We use <b>ChromaDB</b> here because it seamlessly links vectors to interaction metadata locally.</p>
</div>

<div style="background-color: #ffffff; padding: 15px; border: 1px solid #eaeaea; border-radius: 8px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.02);">
  <h3 style="margin-top: 0; color: #4aa3df;">🔹 Keyword vs. Semantic Search</h3>
  <p><b>Keyword Search (Lexical)</b>: Finds matching sequences of characters natively. Suffers heavily from synonyms, typos, and phrasing variations.<br>
  <b>Semantic Search (Vector)</b>: Derives matches from intent and contextual overlap. If you search <i>"Tech company that makes iPhones"</i>, semantic search easily retrieves documents relating to "Apple Inc." without matching a single keyword explicitly.</p>
</div>

<hr style="border: 0; height: 1px; background-image: linear-gradient(to right, rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.1), rgba(0, 0, 0, 0)); margin: 30px 0;">

<h2 style="color: #34495e; font-weight: 500;">🛠️ Technical Overview</h2>
<ul style="list-style-type: square; color: #555;">
  <li><b><code>app.py</code></b>: The root entrypoint powering the fully interactive Streamlit frontend UI.</li>
  <li><b><code>src/pipeline.py</code></b>: The main logic that glues the memory retrieval, LLM interaction, and extraction logic together.</li>
  <li><b><code>src/llm_module.py</code></b>: Communicates with the Groq model utilizing the <code>PREVIOUS CONTEXT</code>.</li>
  <li><b><code>src/memory.py</code></b>: Initializes a persistent ChromaDB store, encoding users' texts automatically into spatial geometry embeddings.</li>
</ul>

<h2 style="color: #34495e; font-weight: 500;">🚀 Getting Started</h2>

<p><b>1. Prerequisites:</b> Ensure you have your Groq API Key set as an environment variable:</p>
<pre style="background-color: #f4f6f8; padding: 10px; border-radius: 5px; border-left: 3px solid #6b7280; font-family: Consolas, monospace;"><code>set GROQ_API_KEY=your_api_key_here</code></pre>

<p><b>2. Installation:</b> Intall all necessary native dependencies:</p>
<pre style="background-color: #f4f6f8; padding: 10px; border-radius: 5px; border-left: 3px solid #6b7280; font-family: Consolas, monospace;"><code>pip install streamlit groq chromadb sentence-transformers</code></pre>

<p><b>3. Run the App:</b> Simply execute the Streamlit interactive dashboard:</p>
<pre style="background-color: #f4f6f8; padding: 10px; border-radius: 5px; border-left: 3px solid #3b82f6; font-family: Consolas, monospace;"><code>streamlit run app.py</code></pre>
<p style="font-size: 0.9em; color: #888;"><i>Streamlit will automatically open an interactive chat portal in your default web browser (typically on port 8501).</i></p>

</div>

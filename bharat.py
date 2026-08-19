import tempfile
import csv
import traceback
import streamlit as st
import pandas as pd
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.duckdb import DuckDbTools
from agno.tools.pandas import PandasTools
from dotenv import load_dotenv
import os
load_dotenv()

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.main{
    background:#F5F7FB;
}

div[data-testid="stMetric"]{
    background:white;
    padding:15px;
    border-radius:15px;
    box-shadow:0px 3px 12px rgba(0,0,0,.12);
}

.stButton>button{
    width:100%;
    height:45px;
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)
# Function to preprocess and save the uploaded file
def preprocess_and_save(file):
    try:
        # Read the uploaded file into a DataFrame
        if file.name.endswith('.csv'):
            df = pd.read_csv(file, encoding='utf-8', na_values=['NA', 'N/A', 'missing'])
        elif file.name.endswith('.xlsx'):
            df = pd.read_excel(file, na_values=['NA', 'N/A', 'missing'])
        else:
            st.error("Unsupported file format. Please upload a CSV or Excel file.")
            return None, None, None
        
        # Parse dates and numeric columns
        for col in df.columns:
            if 'date' in col.lower():
                df[col] = pd.to_datetime(df[col], errors='coerce')
            elif df[col].dtype == 'object':
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    # Keep as is if conversion fails
                    pass
        
        # Create a temporary file to save the preprocessed data
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as temp_file:
            temp_path = temp_file.name
            # Save the DataFrame to the temporary CSV file with quotes around string fields
            df.to_csv(temp_path, index=False, quoting=csv.QUOTE_ALL)
        
        return temp_path, df.columns.tolist(), df  # Return the DataFrame as well
    except Exception as e:
        st.error(f"Error processing file: {e}")
        return None, None, None

# Streamlit app
st.markdown("""
<div style="
background: linear-gradient(90deg,#3B82F6,#7C3AED);
padding:20px;
border-radius:15px;
text-align:center;
color:white;
margin-bottom:20px;
">

<h1>📊 AI Data Analyst</h1>

<h4>Upload CSV • Analyze • Visualize • Ask AI</h4>

</div>
""", unsafe_allow_html=True)

# Sidebar for API keys

# File upload widget
with st.sidebar:

    st.title("📂 Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx"]
    )

    st.divider()

    if uploaded_file is not None:
        st.success("✅ Dataset Uploaded")
        st.write(f"📄 {uploaded_file.name}")


if uploaded_file is not None:
    tab1, tab2, tab3 = st.tabs([
    "📄 Dataset",
    "📈 Dashboard",
    "🤖 AI Assistant"
])
    # Preprocess and save the uploaded file
    temp_path, columns, df = preprocess_and_save(uploaded_file)
    
    if temp_path and columns and df is not None:
        # Display the uploaded data as a table
        with tab1:

            st.subheader("📄 Dataset Preview")

            st.dataframe(
                df,
                use_container_width=True,
                height=500
            )  # Use st.dataframe for an interactive table
        
        # Display the columns of the uploaded data
        with tab2:

            c1,c2,c3,c4 = st.columns(4)

            c1.metric("Rows",len(df))

            c2.metric("Columns",len(df.columns))

            c3.metric("Missing Values",df.isnull().sum().sum())

            c4.metric("Unique Values",df.nunique().sum())
            left,right=st.columns(2)

            with left:

                if "Category" in df.columns:
                    st.subheader("Orders by Category")
                    st.bar_chart(df["Category"].value_counts())

            with right:

                if "City" in df.columns:
                    st.subheader("Orders by City")
                    st.bar_chart(df["City"].value_counts())

            if "Sales_Date" in df.columns:
                st.subheader("Sales Over Time")
                st.line_chart(df.groupby("Sales_Date").size())
        
        # Initialize DuckDbTools
        duckdb_tools = DuckDbTools()
        
        # Load the CSV file into DuckDB as a table
        duckdb_tools.load_local_csv_to_table(
            path=temp_path,
            table="uploaded_data",
        )
        
        # Initialize the Agent with DuckDB and Pandas tools
        data_analyst_agent = Agent(
            model=OpenAIChat(
    id="openai/gpt-4.1-mini",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    max_tokens=500
),      tools=[duckdb_tools, PandasTools()],
            system_message="You are an expert data analyst. Use the 'uploaded_data' table to answer user queries. Generate SQL queries using DuckDB tools to solve the user's query. Provide clear and concise answers with the results.",
            markdown=True,
        )
        
        # Initialize code storage in session state
        if "generated_code" not in st.session_state:
            st.session_state.generated_code = None
        
        # Main query input widget
        with tab3:

            user_query = st.chat_input(
                "Ask anything about your dataset..."
            )
        
        # Add info message about terminal output
            st.info("💡 Check your terminal for a clearer output of the agent's response")
        
            if user_query:
                try:

                    with st.spinner("Processing your query..."):

                        with st.chat_message("user"):
                            st.write(user_query)

                        response = data_analyst_agent.run(user_query)

                        if hasattr(response, "content"):
                            response_content = response.content
                        else:
                            response_content = str(response)

                    with st.chat_message("assistant"):
                        st.markdown(response_content)

                except Exception as e:
                    st.error(str(e))
                    st.code(traceback.format_exc())
"""Streamlit-Chat-App: Nutzer beschreibt eine Filmhandlung, das LLM gibt
strukturiert passende Filme zurueck (siehe chat_structured_output.py).

Start: streamlit run unsere_skripte/streamlit_movie_chat.py
"""
import streamlit as st
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

MODEL_NAME = "deepseek/deepseek-v4-flash"


class MovieOutput(BaseModel):
    title: str
    directory: str = Field(examples=["Lucas, George", "Spielberg, Steven"])
    actors: list[str]
    release_year: int
    revenue: int = Field(description="der Gesamtumsatz in Millionen $")


class MoviesOutput(BaseModel):
    movies: list[MovieOutput]


@st.cache_resource
def get_chain():
    parser = JsonOutputParser(pydantic_object=MoviesOutput)
    messages = [
        ("system", """
            Du bist ein Filmexperte und gibst strukturiert Informationen zu 5 Filmen zurück.
            Halte dich strikt an die vorgegebenen Formatinstrukionen {format_instructions}
            Der Nutzer beschreibt die Handlung bzw. eine Szene des Films.
        """),
        ("user", "Handlung: {handlung}"),
    ]
    prompt_template = ChatPromptTemplate.from_messages(messages=messages).partial(
        format_instructions=parser.get_format_instructions()
    )
    model = ChatOpenRouter(model=MODEL_NAME)
    return prompt_template | model | parser


def render_movies(movies: list[dict]) -> None:
    for movie in movies:
        with st.container(border=True):
            st.subheader(movie["title"])
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Regie:** {movie['directory']}")
                st.markdown(f"**Erscheinungsjahr:** {movie['release_year']}")
            with col2:
                st.markdown(f"**Umsatz:** {movie['revenue']} Mio. $")
                st.markdown(f"**Darsteller:** {', '.join(movie['actors'])}")


st.set_page_config(page_title="Film-Finder", page_icon="🎬")
st.title("🎬 Film-Finder")
st.caption("Beschreibe eine Handlung oder Szene – die KI schlägt passende Filme vor.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_movies(message["movies"])
        else:
            st.markdown(message["content"])

if handlung := st.chat_input("Beschreibe die Handlung eines Films..."):
    st.session_state.messages.append({"role": "user", "content": handlung})
    with st.chat_message("user"):
        st.markdown(handlung)

    with st.chat_message("assistant"):
        with st.spinner("Suche passende Filme..."):
            chain = get_chain()
            antwort = chain.invoke({"handlung": handlung})
            movies = antwort.get("movies", [])
        render_movies(movies)

    st.session_state.messages.append({"role": "assistant", "movies": movies})

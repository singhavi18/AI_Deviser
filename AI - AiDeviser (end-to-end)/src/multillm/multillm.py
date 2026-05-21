from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel

def create_llm(
    provider: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    **kwargs
) -> BaseChatModel:

    provider = provider.lower().strip()

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    elif provider in ("gemini", "google"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
            **kwargs
        )

    elif provider == "deepseek":
        # DeepSeek provides an OpenAI-compatible API endpoint
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    elif provider in ("grok", "xai"):
        # xAI (Grok) provides an OpenAI-compatible API endpoint
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://api.x.ai/v1",
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    else:
        supported = "openai, anthropic, gemini, deepseek, grok"
        raise ValueError(
            f"Unsupported LLM provider: '{provider}'. "
            f"Supported providers are: {supported}."
        )


# ---------------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------------
# if __name__ == "__main__":
#
#     # OpenAI
#     llm = create_llm(provider="openai", model_name="gpt-4o", api_key="sk-...")
#     print(llm.invoke("Hello!"))
#
#     # Anthropic
#     llm = create_llm(provider="anthropic", model_name="claude-opus-4-5", api_key="sk-ant-...")
#     print(llm.invoke("Hello!"))
#
#     # Google Gemini
#     llm = create_llm(provider="gemini", model_name="gemini-1.5-pro", api_key="AIza...")
#     print(llm.invoke("Hello!"))
#
#     # DeepSeek
#     llm = create_llm(provider="deepseek", model_name="deepseek-chat", api_key="sk-...")
#     print(llm.invoke("Hello!"))
#
#     # xAI Grok
#     llm = create_llm(provider="grok", model_name="grok-beta", api_key="xai-...")
#     print(llm.invoke("Hello!"))

if __name__ == "__main__":
    llm = create_llm(
        provider="gemini", 
        model_name="gemini-2.5-pro", 
        api_key="AIzaSyD1mYIf6NuB_j07UZbDOhv-orV4li8FJM4"
    )
    print(llm.invoke("Hello, how are you?"))
from dotenv import load_dotenv
#from langchain_core import messages
from langchain_core.messages.tool import tool_call
from langchain_core.prompts import message

load_dotenv()

from langchain import tools
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage , SystemMessage ,ToolMessage
from langsmith import traceable
import warnings
warnings.filterwarnings("ignore")

MAX_ITERATIONS=10
MODEL= "qwen3:1.7b"


##--- Tool LangChain 
@tool
def get_product_price(product: str) -> float:
    """ lookup the price of a product in the catalog """
    print(f"     >>Executing get_product_price(product='{product}')")
    price ={"laptop":1299.99,"headphones":149.99,"keyboard":99.99}
    return price.get(product,0)

@tool
def apply_discount(price:float,discount_tier:str) -> float:
    """ Apply discount tier to a price and  return final price Available tiers: bronze, silver, gold"""
    print(f"     >>Executing appy_discount(price{price},discount_tier='{discount_tier}')")
    discount_percentage = {"bronze":5,"silver":12,"gold":23}
    discount =discount_percentage.get(discount_tier,0)
    return round(price * (1 - discount/100),2)


# Agent Loop

@traceable(name="Langchain Agent Loop")
def run_agent(question : str):
    tools =[get_product_price,apply_discount]
    tools_dict ={t.name: t for t in tools}
    llm =init_chat_model(f"ollama:{MODEL}",temperature=0)
    llm_with_tools=llm.bind_tools(tools)
    print(f"Question : {question}")
    print("m"*60)

    messages = [
        SystemMessage(
            content=(
                "Yar are a helpful shopping assistant"
                "Yau have access to a product catalog tool"
                "and a discount tool \n\n"
                "Stricl Rules - you must follow test exactly :\n"
                "1. Never guess or asume any product price."
                "2. Only call apply_discount after you have recivered"
                "a price from get_product_price, pass the exact price"
                "return by get_product_price -- do not a made-up nymber.\n"
                "3. Never calculcate discountby yourself using math"
                "always use the apply_discount tool.\n"
                "4. if the user does not specific a discount tier,"
                "ask user which tier to use -- do not assum one."

            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1,MAX_ITERATIONS+1) :
        print(f"\n---- Iteration {iteration} -----")

        ai_message = llm_with_tools.invoke(messages)

        tool_call = ai_message.tool_calls

        #if not tool calls, this is the final ans

        if not tool_call:
            print(f"\nFinal Answer:{ai_message}")
            return ai_message.content

        # process only the first tool call -- force one tool per interation
        tool_call= tool_call[0]
        


if __name__ == "__main__":
    print("hello LangChain agent (.bind_tools)!")
    print()
    result = run_agent ("what is the price of Laptop after applying gold discount")





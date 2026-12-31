from agents import build_search_agent,build_reader_agent,writer_chain,critic_chain,final_chain

def research_pipeline(topic:str,callback=None)->dict:
    state={}

    # Search Agent
    if callback:
        callback("Search Agent", "running", None)
    print("----- Search Agent Working -----")
    search_agent=build_search_agent()
    search_result=search_agent.invoke({"messages":[("user",f"Find recent, reliable and detailed information about: {topic}")]})
    state["search_result"]=search_result["messages"][-1].text
    print(f"Search Result: {state["search_result"]}")
    if callback:
        callback("Search Agent", "completed", state["search_result"])

    # Reader Agent
    if callback:
        callback("Reader Agent", "running", None)
    print("\n----- Reader Agent Working -----")
    reader_agent=build_reader_agent()
    reader_result=reader_agent.invoke({"messages":[("user",f"""Based on the search result about {topic}, pick the best URLs and scrape it for deeper content.
    Search Result: {state["search_result"]}""")]})
    state["reader_result"]=reader_result["messages"][-1].text
    print(f"Reader Result: {state["reader_result"]}")
    if callback:
        callback("Reader Agent", "completed", state["reader_result"])

    research_combined=f"""Search Results: {state["search_result"]}\nDetailed Scraped Content: {state["reader_result"]}""" 
    
    # Writer Chain
    if callback:
        callback("Writer Chain", "running", None)
    print("\n----- Writer Chain Writing -----")
    state["initial_report"]=writer_chain.invoke({"topic":topic,"research":research_combined})
    print(f"Inital Report: {state["initial_report"]}")
    if callback:
        callback("Writer Chain", "completed", state["initial_report"])

    # Critic Chain
    if callback:
        callback("Critic Chain", "running", None)
    print("\n----- Critic Chain is reviewing the report -----")
    state["critic_report"]=critic_chain.invoke({"topic":topic,"research":research_combined,"report":state["initial_report"]})
    print(f"Critic Report: {state["critic_report"]}")
    if callback:
        callback("Critic Chain", "completed", state["critic_report"])

    # Final Draft Chain
    if callback:
        callback("Final Chain", "running", None)
    print("\n----- Drafting the Final Report -----")
    state["final_report"]=final_chain.invoke({"topic":topic,"research":research_combined,"initial_report":state["initial_report"],"critic_report":state["critic_report"]})
    print(f"Final Report: {state["final_report"]}")
    if callback:
        callback("Final Chain", "completed", state["final_report"])

    return state

if __name__ == "__main__":
    topic=input("Please enter the topic of the report: ")
    research_pipeline(topic)
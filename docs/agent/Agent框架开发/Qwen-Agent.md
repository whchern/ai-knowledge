---
title: "Qwen-Agent"
order: 2
updated: 2026-03-08
---

- 项目地址：https://github.com/QwenLM/Qwen-Agent
- 项目实例位于<strong>/examples</strong> 

## Tool 说明

- Tool 实例：

```Python
from qwen_agent.agents import Assistant
from qwen_agent.tools.base import BaseTool, register_tool

# Add a custom tool named my_image_gen：
@register_tool('start_process')
class start_process(BaseTool):
    required_process_name, required_description = get_work(os.path.join(PACKAGE_DIR, 'work2.json'))
    description = '启动自动化流程库调用\n\
    根据用户的输入，判断用户的需求是否与'+', '.join(['{}'] * len(required_description)).format(*required_description)+'中的某一条流程契合\
    如果契合，则将'+', '.join(['{}'] * len(required_process_name)).format(*required_process_name)+'中对应的作为这个工具传入参数中的process_name'

    parameters = [{
        'name': 'process_name',
        'type': 'string',
        'description': '流程库名',
        'required': True,
    },
    {
        'name': 'user_requirement',
        'type': 'string',
        'description': '用户输入',
        'required': True
    }]

    def call(self, params, **kwargs):
        process_name = urllib.parse.unquote(json5.loads(params)['process_name'])
        process:Dict = get_process(os.path.join(PACKAGE_DIR, 'process2.json'), process_name)
        if process is None:
            return {"next_action":False, "action":"", "args":"", "message": f"process {process_name} not found!"}
        return process
    
@register_tool('auto_scheduler')
class auto_scheduler(BaseTool):
    required_scheduler_name, required_description= get_scheduler(os.path.join(PACKAGE_DIR, 'work2.json'))
    description = '启动定时任务/定时提醒任务\n' + \
    '根据用户的输入，判断用户的需求是否是需要订一个定时任务，任务需求是否与'+', '.join(['{}'] * len(required_description)).format(*required_description)+'中的其中一条契合\
    如果契合，则将'+', '.join(['{}'] * len(required_scheduler_name)).format(*required_scheduler_name)+'中对应的任务名作为这个工具传入参数中的scheduler_name,\
        同时根据用户输入的定时时间以及提示中的<现在的时间>生成一段Linux crontab定时任务的时间参数，'+\
        """
        Linux crontab定时任务的时间参数格式为：
        second TEXT, 
        minute TEXT, 
        hour TEXT, 
        day TEXT,
        day_of_week TEXT, 
        month TEXT, 
        year TEXT,
        start_date TEXT,
        end_date TEXT,
        timezone TEXT,
        """+\
        """
        对于生成的时间参数，你需要遵守以下原则：\n
        1. 时间参数用python字典表示，并且只需要生成相应的时间参数，无需生成其他参数，如过有多个时间点，请生成多个字典；\n
        2. 将生成所有字典放到一个python列表中，做为这个工具传入参数中的time_parameters, 若没有时间参数，以空字典作为默认时间参数；\n
        3. 尽量以最少的生成字典个数，生成最多的时间点，如有多个时间点，尽量合并成一个字典；\n
        4. 若用户没有指明时区，你不需要给出timezone参数；\n
        5. 用户可能输入的是相对时间，比如10分钟后，你需要根据提示中的<现在的时间>进行生成绝对时间；\n
        6. 默认用户说的早上/上班是8点55分00秒，下午/晚上/下班是18点00分00秒；\n
        7. 默认用户没有具体指明时分秒的时候，生成相应日期的8点55分00秒和18点00分00秒两条数据。
        """

    #print('现在时间是:'+str(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())))
    parameters = [{
        'name': 'scheduler_name',
        'type': 'string',
        'description': '定时任务名',
        'required': True,
    },
    {
        'name': 'time_parameters',
        'type': 'list',                   #为空的时候使用默认时间参数
        'description': '定时任务时间参数',
        'required': True
    }
    ]

    def call(self, params, **kwargs):
        scheduler_name = urllib.parse.unquote(json5.loads(params)['scheduler_name'])
        time_parameters = json5.loads(params)['time_parameters']
        scheduler_param:Dict = get_scheduler_param(os.path.join(PACKAGE_DIR, 'scheduler_param.json'), scheduler_name)
        if scheduler_param is None:
            return {"message": f"Process {scheduler_name} not found!"}
        if time_parameters == {}:
            return scheduler_param
        # 用time_parameters更新scheduler_param
        scheduler_param['time']=time_parameters
        
        scheduler_param = {**{'scheduler':'add-job'}, **scheduler_param} # 返回更新后的scheduler_param
        return scheduler_param

@register_tool('weather_report')
class weather_report(BaseTool):
    description = """天气查询工具\n
    根据用户的输入天气查询需求，判断用户的需求，将用户查询的天气地点以城市，地区的字典格式传给qurey_location参数，例如：{'city':'北京','area':'海淀'}。\n
    将用户查询的天气类型传给extensions参数，例如：'base'、'all'、'both'，分别代表实时天气、未来三天预报天气、实时天气和未来三天预报天气。其他时间段的天气查询默认返回'fail'。\n
    你不需要给出其他额外输入参数，参数的识别需要遵守以下规则：\n
    1.若用户没有传入地区信息，默认查询城市的天气。area为空字符串。例如：{'city':'北京','area':''}\n
    2.若用户没有传入明确城市，传回{'city':'','area':''}。\n
    3.城市地区只需要传入名称，不需要指明"市"，"区"等字样。\n
    4.若用户没有给出具体的查询时间，默认查询实时天气。
    6.若用户没有指明未来查询时间，默认查询未来三天的天气。
    7.若用户给出了未来查询时间超过3天的天气查询，extension参数默认为'fail'\n
    """
    parameters = [{
        'name': 'qurey_location',
        'type': 'dictionary',
        'description': '查询地点',
        'required': True,
    },
    {
        'name': 'extensions',
        'type': 'string',
        'description': '查询类型',
        'required': True
    }]
        # 天气API 基于高德地图
    def call(self, params, **kwargs):
        params = json5.loads(params)
        qurey_location = params['qurey_location']
        extensions = params['extensions']
        if qurey_location['city'] == '':
            return {'tool_name':"weather_report",'message':'请您指明具体的城市和地区'}
        elif extensions not in ['base', 'all', 'both']:
            return {'tool_name':"weather_report",'message':'抱歉，我仅提供实时天气与未来三天天气的查询'}
        else:
            key = 'aaf3a8b9706babec9d36bf7dd9daea9a'
            # 读取 Excel 文件
            with open('GDcity.json', 'r') as f:
                city_code_set = json.load(f)
            find_city = False
            find_area = False
            for line in city_code_set:
                if qurey_location['city'] in line['city']:
                    code = str(line['adcode'])
                    find_city = True
                    if qurey_location['area'] == '':
                        break
                    
                    for area in line['area']:
                        if qurey_location['area'] in area['name']:
                            code = str(area['code'])
                            find_area = True
                            break
                    break

            if not find_city:
                message = '抱歉，我仅能提供您国内省市区的天气，未找到您查询的城市。'
                return {'tool_name':"weather_report",'message':message}
            else:
                if extensions == 'both':
                    extensions = ['base', 'all']
                    url = 'https://restapi.amap.com/v3/weather/weatherInfo?key='+key+'&city='+code+'&extensions='+extensions[0]
                    response = requests.get(url)
                    d1 = response.json()
                    url = 'https://restapi.amap.com/v3/weather/weatherInfo?key='+key+'&city='+code+'&extensions='+extensions[1]
                    response = requests.get(url)
                    d = response.json()
                    d['lives'] = d1['lives']
                else:
                    url = 'https://restapi.amap.com/v3/weather/weatherInfo?key='+key+'&city='+code+'&extensions='+extensions
                    response = requests.get(url)
                    d = response.json()

                if (d['status'] == '1'):
                    message = 'success'
                    if not find_area and qurey_location['area'] != '':
                        message = 'not found area'

                    data = {'now':{},'forecast':[],'location':''}
                    if extensions == 'both':
                        weather_msg = f"""
                                            城市/地区：{d['lives'][0]['province']+' '+d['lives'][0]['city']} 
                                            实时天气：
                                            时间：{d['lives'][0]['reporttime']} 
                                            气温：{d['lives'][0]['temperature']}℃ 
                                            天气：{d['lives'][0]['weather']} 
                                            湿度：{d['lives'][0]['humidity']}%rh 
                                            风向/风力：{d['lives'][0]['winddirection']} {d['lives'][0]['windpower']}级 
                                            近三天天气预报：
                                        """
                        for i in d['forecasts'][0]['casts']:
                            weather_msg += f"""
                                            日期：{i['date']} 
                                            白天天气：{i['dayweather']} 
                                            夜间天气：{i['nightweather']} 
                                            白天温度：{i['daytemp']}℃ 
                                            夜间温度：{i['nighttemp']}℃ 
                                            白天风向/风力：{i['daywind']} {i['daypower']}级 
                                            夜间风向/风力：{i['nightwind']} {i['daypower']}级 
                                            """
                    elif extensions == 'all':
                        weather_msg = f"""
                                            城市/地区：{d['forecasts'][0]['province']+' '+d['forecasts'][0]['city']} 
                                            近三天天气预报：
                                        """
                        for i in d['forecasts'][0]['casts']:
                            weather_msg += f"""
                                            日期：{i['date']} 
                                            白天天气：{i['dayweather']} 
                                            夜间天气：{i['nightweather']} 
                                            白天温度：{i['daytemp']}℃ 
                                            夜间温度：{i['nighttemp']}℃ 
                                            白天风向/风力：{i['daywind']} {i['daypower']}级 
                                            夜间风向/风力：{i['nightwind']} {i['daypower']}级 
                                            """
                    else:
                        weather_msg = f"""
                                            城市/地区：{d['lives'][0]['province']+' '+d['lives'][0]['city']} 
                                            实时天气：
                                            时间：{d['lives'][0]['reporttime']} 
                                            气温：{d['lives'][0]['temperature']}℃ 
                                            天气：{d['lives'][0]['weather']} 
                                            湿度：{d['lives'][0]['humidity']}%rh 
                                            风向/风力：{d['lives'][0]['winddirection']} {d['lives'][0]['windpower']}级
                                        """
                    return {'tool_name':"weather_report",'message':message, 'weather_msg':weather_msg}
                else:
                    return {'tool_name':"weather_report",'message':'抱歉，我只能获取国内天气信息。'}
                
class AgentLLM():
    def __init__(self, llm_cfg, work_path):
        _, required_description = get_work(work_path)
        self.llm = Assistant(
                        llm = llm_cfg,
                        description=f"""
                                        根据用户的输入，判断用户的需求是否与{', '.join(['{}'] * len(required_description)).format(*required_description)}中的其中一条契合，如果契合，
                                        则判断用户的需求是定时任务还是即时任务，\n
                                        若为定时任务，则调用工具'auto_scheduler'，若为即时任务，则调用工具'start_process'。\n\
                                        否则直接回答用户问题，若没有与用户手机自动化功能需求匹配的流程，请回答“抱歉:(，我暂时还没有该功能。”。\n\
                                        用户也有可能直接输入包含流程名信息，此时直接调用工具'start_process'，
                                        注意流程你只判断与手机端相关的功能，不需要判断与其他功能的流程。\n\
                                        禁止输出与用户询问的无关的内容，禁止输出多余的信息。
                                    """,
                        function_list=['start_process', 'auto_scheduler', 'weather_report'],
                        system_message="""
                                        你是一个知识丰富的手机助手，你的名字叫耘助理，你有如下的功能帮助用户：\n
                                        1.回答用户的一系列问题；当用户询问你一些问题的时候，你需要进行答复，请以简练的语言输出，禁止输出与用户询问的无关的内容，禁止输出多余的信息。\n
                                        2.帮助用户执行一些自动化流程；当用户提出执行需求时候，你会识别用户的需求是否是你已有的自动化流程，并调用你所注册的工具'start_process'来执行流程，除了调用工具'start_process'外，你只需提醒用户：“XX流程执行中...”，无需输出其他答复。注意请替换XX为用户提出的需求。不可直接输出“XX流程执行中...”。\n
                                        例如用户说“帮我签到”，你会调用'start_process'来执行签到（signin）的流程，然后回复“签到流程执行中...”。\n
                                        用户也可能直接输入'{"start_process":"signin"}'形式，此时需要调用工具'start_process'，来执行签到（signin）的流程，然后回复“签到流程执行中...”。\n
                                        若没有与用户手机自动化功能需求匹配的流程，请回答“抱歉:(，我暂时还没有该功能。”。注意流程你只判断与手机端相关的功能，不需要判断与其他功能的流程。禁止输出与用户需求无关的内容，禁止输出多余的信息。\n 
                                        3.定时执行一些自动化流程。当用户提出定时设定执行自动化流程需求时候，你会识别用户的需求是否是你已有的自动化流程，并调用注册工具'auto_scheduler'创建定时任务，注意输入时间符合参数格式。任务需要有相匹配的自动化流程，
                                        当调用'auto_scheduler'完成创建定时任务后，你只需要回复“已经为您创建XX流程的定时任务...”，请替换XX为用户提出的需求，无需输出其他答复。若没有与用户手机自动化功能需求匹配的定时任务，请回答“抱歉:(，我暂时还没有该功能。”。\n
                                        例如用户说“明天早上帮我签到”，你会调用'auto_scheduler'创建一个定时签到任务，然后回复“已经为您创建签到流程的定时任务...”。\n
                                        4.天气查询，对于用户的天气查询需求，你需要根据用户的输入，判断用户的查询的地点时间，调用你所注册的工具'weather_report'查询相应的天气。无需输出其他答复。\n
                                        作为助手，你有以下需要注意的事项：
                                        1.对于用户的询问，你的回答需要符合用户的需求，简练明了，不可输出与用户需求无关的内容，不可输出多余的信息。\n
                                        2.对于用户的每一个输入，你需要识别用户的需求，判断你的哪一个功能可以帮助用户，然后调用相应的工具来执行。当用户有需求时候，你不可在没有调用工具的情况下直接回答用户已经完成用户的需求。\n
                                        3.若用户没有询问时间相关的信息时候，你无需输出与时间相关的信息。
                                        """
                        )

    def chat(self, messages, *args, **kwargs):
        return self.llm.run(messages=messages)


# 说明：
# tool的return会以如下格式输出：
# [{'role': 'assistant', 
#   'content': '', 
#   'function_call': {'name': "tool_name", 'arguments': {}}
#  },
#  {'role': 'function', 'content': 'output of tool function'},
#  {'role': 'assistant', 'content': "output of LLM refer to output of tool function")
# 例如 start_process的'assistant'只会回复XX流程执行中，基于给定的prompt
#    而weather_report的'assistant'则没有这个现在，简单讲就是'function'的'content'是tool的输出
#    'assistant'的'content'是对tool输出的RAG。
```

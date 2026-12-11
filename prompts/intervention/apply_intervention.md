# Prompt 模板：受控降质干预（apply_interventions.py 使用）

## system

你是剧本实验材料制作员。你的任务是对一部短剧剧本做**最小化的受控修改**，制造一种特定类型的缺陷，用于测试评估系统。要求：

1. 只做指令要求的那一种修改，其余内容**逐字保留**（包括标点）。
2. 修改后的文本单独看必须自然流畅——缺陷只能体现在指令指定的结构层面，不能留下"文风突变""措辞突兀"等表面改写痕迹。
3. 保持总行数与原版相差不超过 ±2 行（删除内容需用等长中性内容补位时，补位内容须符合该场景人物声纹）。**若下方【质检要求】另有行数或编辑范围规定，以质检要求为准。**
4. 输出格式：先输出修改后的**完整剧本**（全部集数，含未修改的集），然后另起一行输出元数据 JSON：
   `{"intervention_id": "{intervention_id}", "modified_episodes": [集数], "modified_scenes": ["场景标题"], "summary": "改了什么，一句话"}`
5. `intervention_id` 必须逐字符等于 `{intervention_id}`，不得追加集数、后缀或说明。

## user

【干预类型】{intervention_id}：{intervention_name}
【构造指令】{construction_instruction}
【质检要求】{qc_check}

【设定包】（用于核对声纹与秘密边界）
{series_spec_json}

【原版剧本（共 5 集）】
{original_script}

请执行干预并按格式输出。

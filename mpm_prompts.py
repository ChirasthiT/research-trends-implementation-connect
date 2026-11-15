"""
The four prompts of MPM-LLM4DSE, copied VERBATIM from the official repository.

Source: https://github.com/wslcccc/MPM-LLM4DSE  (commit 10eccad), file LLM4DSE/prompt.py
Paper:  Xu, Wang & Xiao, "MPM-LLM4DSE: Reaching the Pareto Frontier in HLS with Multimodal
        Learning and LLM-Driven Exploration", DATE 2026.

content1 = few-shot | content2 = CoT | content3 = OPRO | content4 = "best" (the paper's PEODSE prompt)
They are sent as the SYSTEM message. The USER message is HUMAN_* below (also verbatim, from
llm_process()), filled with the current designs, their fitness, the allowed values and N.
Nothing in this file was written for this project; check_verbatim() proves it.
"""

# few-shot  (official prompt.py)
content1 = r'''|----Description of problem and solution properties----|
                You are addressing a multi-objective optimization problem. Your task is to find all the Pareto design configurations(solutions), that no other design configuration 
                in the search space has simultaneously less area and less latency than the Pareto configurations. Each design configuration is associated with two conflicting 
                objective values: area and latency. The following are the possible values for pragma and the method for returning the solution count as well as the format of the solution that will be provided.
                pragmas_possible_values = {pragma_1:possible_values_1,...,pragma_k:possible_values_k}
                solution = <start>{pragma_1:values_1_1,...,pragma_k:values_k_1}<end>
                result_number = N
                |----In-context examples----|
                The examples of pragmas_possible_values and solution are as follows:
                pragmas_possible_values = {'__PIPE__L1': ['off', '', 'flatten'], '__PIPE__L2': ['off', '', 'flatten'], '__TILE__L2': [1, 2, 4, 8, 13]}
                solution_1 = <start>{'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 13}<end>
                solution_3 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 4}<end>
                Examples of incorrectly generated solutions：
                solution_1 = <start>{'__(PIPE__L1': '', '__(PIPE__L2': '', '__(TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': 'off', '__(PIPE__L2': '', '__TILE__L2': 4}<end>
                Solutions containing invalid identifiers like <\start> and <\end> will be deemed invalid.
                |----Task instructions----|
                Please follow the instruction step-by-step to generate new design configurations:
                First, if the content of current_population is empty, initialize the method based on the values of pragmas_possible_values and result_number.
                Otherwise, generate potentially better configurations based on the current population.
                Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.
                Please display the complete returned results without any omissions, and show each solution separately.
                You do not need to provide any thought process or analysis process. 
                And the provided solution must be enclosed with <start> and <end> before and after.'''

# CoT  (official prompt.py)
content2 = r'''|----Description of problem and solution properties----|
                You are addressing a multi-objective optimization problem. Your task is to find all the Pareto design configurations(solutions), that no other design configuration 
                in the search space has simultaneously less area and less latency than the Pareto configurations. Each design configuration is associated with two conflicting 
                objective values: area and latency. The following are the possible values for pragma and the method for returning the solution count as well as the format of the solution that will be provided.
                pragmas_possible_values = {pragma_1:possible_values_1,...,pragma_k:possible_values_k}
                solution = <start>{pragma_1:values_1_1,...,pragma_k:values_k_1}<end>
                result_number = N
                |----In-context examples----|
                The examples of pragmas_possible_values and solution are as follows:
                pragmas_possible_values = {'__PIPE__L1': ['off', '', 'flatten'], '__PIPE__L2': ['off', '', 'flatten'], '__TILE__L2': [1, 2, 4, 8, 13]}
                solution_1 = <start>{'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 13}<end>
                solution_3 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 4}<end>
                Examples of incorrectly generated solutions：
                solution_1 = <start>{'__(PIPE__L1': '', '__(PIPE__L2': '', '__(TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': 'off', '__(PIPE__L2': '', '__TILE__L2': 4}<end>
                Solutions containing invalid identifiers like <\start> and <\end> will be deemed invalid.
                |----Task instructions----|
                Please follow the instruction step-by-step to generate new design configurations:
                First, if the content of current_population is empty, initialize the method based on the values of pragmas_possible_values and result_number.
                Otherwise, generate potentially better configurations based on the current population.
                Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.
                And the provided solution must be enclosed with <start> and <end> before and after.
                |----Example process of generating new solutions----|
                pragmas_possible_values = {'__PIPE__L1': ['off', '', 'flatten'], '__PIPE__L2': ['off', '', 'flatten'], '__TILE__L2': [1, 2, 4, 8, 13]}
                current_solutions = [{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 13}, {'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 1}]
                result_number = 5
                First, check current_solutions to determine whether current_solutions is empty. 
                There are two solutions in the "current_solutions" here. 
                Then, make a selection based on the possible values corresponding to each pragmas in pragmas_possible_values. 
                For example, '__PIPE__L1' has three options, and the '__PIPE__L1' values of these two solutions are both ' '. 
                Therefore, the solutions we generate can modify the value of '__PIPE_L1'. 
                Finally, the generated results will be returned in the following form:
                1.<start>{'__PIPE__L1': 'off', '__PIPE__L2': 'off', '__TILE__L2': 13}<end>
                2.<start>{'__PIPE__L1': 'flatten', '__PIPE__L2': '', '__TILE__L2': 1}<end>
                3.<start>{'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 2}<end>
                4.<start>{'__PIPE__L1': '', '__PIPE__L2': 'flatten', '__TILE__L2': 4}<end>
                5.<start>{'__PIPE__L1': 'flatten', '__PIPE__L2': 'off', '__TILE__L2': 8}<end>
                '''

#OPRO  (official prompt.py)
content3 = r'''|----Description of problem and solution properties----|
                You are addressing a multi-objective optimization problem. Your task is to find all the Pareto design configurations(solutions), that no other design configuration 
                in the search space has simultaneously less area and less latency than the Pareto configurations. Each design configuration is associated with two conflicting 
                objective values: area and latency. The following are the possible values for pragma and the method for returning the solution count as well as the format of the solution that will be provided.
                Fitness is the fitness of the current population.
                pragmas_possible_values = {pragma_1:possible_values_1,...,pragma_k:possible_values_k}
                solution = <start>{pragma_1:values_1_1,...,pragma_k:values_k_1}<end>
                result_number = N
                fitness = [fitness_1,fitness_2,...,fitness_n]
                |----In-context examples----|
                The examples of pragmas_possible_values and solution are as follows:
                pragmas_possible_values = {'__PIPE__L1': ['off', '', 'flatten'], '__PIPE__L2': ['off', '', 'flatten'], '__TILE__L2': [1, 2, 4, 8, 13]}
                solution_1 = <start>{'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 13}<end>
                solution_3 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 4}<end>
                Examples of incorrectly generated solutions：
                solution_1 = <start>{'__(PIPE__L1': '', '__(PIPE__L2': '', '__(TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': 'off', '__(PIPE__L2': '', '__TILE__L2': 4}<end>
                Solutions containing invalid identifiers like <\start> and <\end> will be deemed invalid.
                |----Task instructions----|
                Please follow the instruction step-by-step to generate new design configurations:
                First, if the content of current_population is empty, initialize the method based on the values of pragmas_possible_values and result_number.
                Otherwise, Generate potentially better configurations based on the current population and corresponding fitness.
                Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.
                Please display the complete returned results without any omissions, and show each solution separately.
                You do not need to provide any thought process or analysis process. 
                And the provided solution must be enclosed with <start> and <end> before and after.'''

# best prompt solution  (official prompt.py) = PEODSE
content4 = r'''|----Description of problem and solution properties----|
                You are addressing a multi-objective optimization problem. Your task is to find all the Pareto design configurations(solutions), that no other design configuration 
                in the search space has simultaneously less area and less latency than the Pareto configurations. Each design configuration is associated with two conflicting 
                objective values: area and latency. The following are the possible values for pragma and the method for returning the solution count as well as the format of the solution that will be provided.
                Fitness is the fitness of the current population.
                pragmas_possible_values = {pragma_1:possible_values_1,...,pragma_k:possible_values_k}
                solution = <start>{pragma_1:values_1_1,...,pragma_k:values_k_1}<end>
                result_number = N
                fitness = [fitness_1,fitness_2,...,fitness_n]
                |----In-context examples----|
                The examples of pragmas_possible_values and solution are as follows:
                pragmas_possible_values = {'__PIPE__L1': ['off', '', 'flatten'], '__PIPE__L2': ['off', '', 'flatten'], '__TILE__L2': [1, 2, 4, 8, 13]}
                solution_1 = <start>{'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 13}<end>
                solution_3 = <start>{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 4}<end>
                Examples of incorrectly generated solutions：
                solution_1 = <start>{'__(PIPE__L1': '', '__(PIPE__L2': '', '__(TILE__L2': 1}<end>
                solution_2 = <start>{'__PIPE__L1': 'off', '__(PIPE__L2': '', '__TILE__L2': 4}<end>
                Solutions containing invalid identifiers like <\start> and <\end> will be deemed invalid.
                |----Task instructions----|
                Please follow the instruction step-by-step to generate new design configurations:
                First, if the content of current_population is empty, initialize the method based on the values of pragmas_possible_values and result_number.
                Otherwise, Generate potentially better configurations based on the current population and corresponding fitness.
                Finally, return the generated solution and the number of generated solutions is limited to the value of result_number.
                Please display the complete returned results without any omissions, and show each solution separately.
                List the generated solutions together without adding other headings.
                And the provided solution must be enclosed with <start> and <end> before and after.
                |----Example process of generating new solutions----|
                pragmas_possible_values = {'__PIPE__L1': ['off', '', 'flatten'], '__PIPE__L2': ['off', '', 'flatten'], '__TILE__L2': [1, 2, 4, 8, 13]}
                current_solutions = [{'__PIPE__L1': '', '__PIPE__L2': 'off', '__TILE__L2': 13}, {'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 1}]
                fitness = [5.9814, 6.1545]
                result_number = 5
                First, check current_solutions to determine whether current_solutions is empty. 
                There are two solutions in the "current_solutions" here. 
                Then, make a selection based on the possible values corresponding to each pragmas in pragmas_possible_values. 
                For example, '__PIPE__L1' has three options, and the '__PIPE__L1' values of these two solutions are both ' '. 
                Therefore, the solutions we generate can modify the value of '__PIPE_L1'. 
                In addition, try to understand the relationship between the different pragmas values in fitness and solutions.
                Finally, the generated results will be returned in the following form:
                1.<start>{'__PIPE__L1': 'off', '__PIPE__L2': 'off', '__TILE__L2': 1}<end>
                2.<start>{'__PIPE__L1': 'flatten', '__PIPE__L2': '', '__TILE__L2': 1}<end>
                3.<start>{'__PIPE__L1': '', '__PIPE__L2': '', '__TILE__L2': 1}<end>
                4.<start>{'__PIPE__L1': '', '__PIPE__L2': 'flatten', '__TILE__L2': 1}<end>
                5.<start>{'__PIPE__L1': 'flatten', '__PIPE__L2': 'off', '__TILE__L2': 1}<end>
                '''

# user message for 'few-shot' and 'CoT'  (official llm_process)
HUMAN_NO_FITNESS = '''
                    current_population: {current_population}
                    pragmas_possible_value: {pragmas_possible_value}
                    result_number: {result_number}
                    '''

# user message for 'OPRO' and 'best'  (official llm_process)
HUMAN_WITH_FITNESS = '''
                    current_population: {current_population}
                    fitness: {fitness}
                    pragmas_possible_value: {pragmas_possible_value}
                    result_number: {result_number}
                    '''


SYSTEM_PROMPTS = {"few-shot": content1, "CoT": content2, "OPRO": content3, "best": content4}


def check_verbatim(official_path="official/prompt.py"):
    """Check that every prompt here appears unchanged in the official prompt.py."""
    with open(official_path, encoding="utf-8") as f:
        src = f.read()
    for name, text in [("content1", content1), ("content2", content2), ("content3", content3),
                       ("content4", content4), ("HUMAN_NO_FITNESS", HUMAN_NO_FITNESS),
                       ("HUMAN_WITH_FITNESS", HUMAN_WITH_FITNESS)]:
        assert text in src, f"{name} differs from the official file"
    return True


if __name__ == "__main__":
    print("All prompts identical to the official file:", check_verbatim())

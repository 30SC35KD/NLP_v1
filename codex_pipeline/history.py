from core import SYSTEM
def make_history(row,previous,error):
    user=f"Compiler diagnostics:\n{row['error']}\n\nProof state:\n{row.get('state','')}\n\nIncorrect Lean file:\n```lean\n{row['bad']}\n```\n\nReturn the corrected proof body in <proof> tags."
    feedback='The previous attempt did not pass Lean. Consider both the original incorrect proof and your previous attempt. Fix the proof using these diagnostics:\n'+error+'\nReturn only the corrected proof body in <proof> tags; keep the original theorem and imports fixed.'
    return [{'role':'system','content':SYSTEM},{'role':'user','content':user},{'role':'assistant','content':previous},{'role':'user','content':feedback}]

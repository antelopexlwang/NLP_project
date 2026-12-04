import copy
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import student_light_audit as light


class CodecTests(unittest.TestCase):
    def test_plain_and_single_fenced_json_preserve_values(self):
        raw='  {"formula":"x > 0", "text":"a  b"}  '
        value,meta=light.decode_object(raw)
        self.assertEqual(value,{'formula':'x > 0','text':'a  b'})
        self.assertFalse(meta['semantic_text_edited'])
        wrapped='```json\n'+raw+'\n```'
        self.assertEqual(light.decode_object(wrapped)[0],value)
        self.assertIn('single_outer_code_fence',light.decode_object(wrapped)[1]['transformations'])
        self.assertEqual(raw,'  {"formula":"x > 0", "text":"a  b"}  ')

    def test_commentary_multiple_objects_truncation_and_arrays_are_rejected(self):
        for text in ['Explanation\n{"x":1}','{"x":1}{"y":2}','[]','```json\n{"x":1}\n```\nOther text','{"x":']:
            with self.assertRaises(ValueError):light.decode_object(text)
        with self.assertRaises(ValueError):light.decode_object('{"x":1}','length')
        with self.assertRaises(ValueError):light.decode_object('   ','stop')

    def test_duplicates_nonfinite_and_trailing_commas_are_not_repaired(self):
        for text in ['{"x":1,"x":2}','{"x":NaN}','{"x":Infinity}','{"x":1,}']:
            with self.assertRaises(ValueError):light.decode_object(text)

    def test_outer_bom_only_is_normalized(self):
        self.assertEqual(light.decode_object('\ufeff {"x":"\ufeffinside"}')[0],{'x':'\ufeffinside'})

    def test_quote_compatibility_collapses_whitespace_not_math_or_case(self):
        self.assertTrue(light.source_quote('a   + b','a \n + b'))
        self.assertFalse(light.source_quote('a-b','a + b'))
        self.assertFalse(light.source_quote('A + b','a + b'))
        self.assertFalse(light.source_quote('12','1 2'))
        self.assertFalse(light.source_quote('12','312'))
        self.assertFalse(light.source_quote('a','data'))
        self.assertTrue(light.source_quote('x=2','y=x=2,z'))
        self.assertFalse(light.source_quote('a+b','a + b'))
        self.assertFalse(light.source_quote('', 'source'))


class SmallAuditTests(unittest.TestCase):
    def setUp(self):
        self.scenario='Let x be real and nonzero. The requested quantity is x squared.'
        self.reference='x is a nonzero real number; characterize x squared.'
        self.draft=json.dumps({field:[field] for field in light.pilot.FIELDS})
        self.rows=light.statements(self.draft)
        self.source={'source_status':'consistent','source_issues':[], 'roles':{'x':'real input'},
                     'facts':[{'id':'F1','text':'x is real and nonzero','quote':'x be real and nonzero'}],
                     'target':'the square of x'}
        self.local={'checks':[{'id':r['id'],'status':'supported','reason':'Given in source.',
                               'source_quote':'x be real and nonzero','test':'','hint':''} for r in self.rows]}
        self.global_result={'source_status':'consistent',
                            'global_checks':{n:{'status':'pass','reason':'Source relations are preserved.'} for n in light.previous.GLOBAL_CHECKS},
                            'claim_review':[],'missing_facts':[],'issues':[], 'guidance':['Keep the equivalent model.']}

    def test_source_specification_never_receives_student_draft_or_answer(self):
        msg=light.source_messages({'question':self.scenario,'reference':self.reference,'answer':'private','draft':'private'})
        data=json.loads(msg[1]['content'])
        self.assertEqual(set(data),{'scenario','reference_problem'})
        self.assertNotIn('private',msg[1]['content'])
        self.assertIn('JSON',msg[0]['content'])

    def test_source_fact_ids_are_assigned_without_changing_semantic_text(self):
        value=copy.deepcopy(self.source)
        value['facts']=[{k:v for k,v in r.items() if k!='id'} for r in value['facts']]
        original=copy.deepcopy(value)
        result=light.parse_source(value,self.scenario,self.reference)
        self.assertEqual(value,original)
        self.assertEqual(result['facts'][0]['id'],'F1')
        self.assertEqual(result['facts'][0]['text'],original['facts'][0]['text'])

    def test_reference_only_fact_or_unexplained_source_mismatch_is_rejected(self):
        value=copy.deepcopy(self.source)
        value['facts']=[{'text':'hidden number','quote':'REFERENCE_ONLY'}]
        with self.assertRaises(ValueError):light.parse_source(value,self.scenario,self.reference)
        value['source_status']='mismatch'
        with self.assertRaises(ValueError):light.parse_source(value,self.scenario,self.reference)

    def test_blocks_are_small_and_have_exact_nonduplicate_coverage(self):
        many=[{'id':f'S{i}'} for i in range(17)]
        sizes=[len(x) for x in light.blocks(many)]
        self.assertEqual(sizes,[6,6,5])
        self.assertEqual([r for block in light.blocks(many) for r in block],many)
        light.parse_local(self.local,self.rows,self.scenario)
        missing=copy.deepcopy(self.local);missing['checks'].pop()
        with self.assertRaises(ValueError):light.parse_local(missing,self.rows,self.scenario)
        duplicate=copy.deepcopy(self.local);duplicate['checks'].append(duplicate['checks'][0])
        with self.assertRaises(ValueError):light.parse_local(duplicate,self.rows,self.scenario)

    def test_redundancy_and_error_need_explicit_implication_or_counterexample(self):
        for status in ['redundant','error']:
            value=copy.deepcopy(self.local)
            value['checks'][0].update(status=status,test='',hint='Local correction.' if status=='error' else '')
            with self.assertRaises(ValueError):light.parse_local(value,self.rows,self.scenario)
            value['checks'][0]['test']='The existing nonzero condition already implies this restriction.'
            light.parse_local(value,self.rows,self.scenario)

    def test_error_judgment_needs_an_actual_scenario_citation(self):
        value=copy.deepcopy(self.local)
        value['checks'][0].update(status='error',source_quote='NOT_IN_SCENARIO',test='logical witness',hint='local hint')
        with self.assertRaises(ValueError):light.parse_local(value,self.rows,self.scenario)

    def test_global_challenge_must_cover_every_local_flag(self):
        checks=copy.deepcopy(self.local['checks'])
        checks[0]['status']='error'
        with self.assertRaises(ValueError):light.parse_global(self.global_result,self.rows,self.source,checks,self.scenario)
        value=copy.deepcopy(self.global_result)
        value['claim_review']=[{'id':'S1','decision':'dismiss','reason':'Redundant restriction.',
                               'test':'The source already implies the proposed restriction.'}]
        light.parse_global(value,self.rows,self.source,checks,self.scenario)
        self.assertEqual(light.feedback_from(self.source,value,self.rows)['verdict'],'keep')

    def test_confirmed_error_needs_a_local_source_grounded_repair(self):
        checks=copy.deepcopy(self.local['checks']);checks[0]['status']='error'
        value=copy.deepcopy(self.global_result)
        value['claim_review']=[{'id':'S1','decision':'confirm','reason':'Wrong role.', 'test':'Two different source states were equated.'}]
        with self.assertRaises(ValueError):light.parse_global(value,self.rows,self.source,checks,self.scenario)
        value['issues']=[{'id':'S1','source_quote':'x be real and nonzero','problem':'Wrong variable role.',
                          'hint':'Keep the source variable role.','test':'The source explicitly gives this input.'}]
        light.parse_global(value,self.rows,self.source,checks,self.scenario)
        self.assertEqual(light.feedback_from(self.source,value,self.rows)['verdict'],'revise')

    def test_dismissed_claim_cannot_still_emit_a_correction(self):
        checks=copy.deepcopy(self.local['checks']);checks[0]['status']='error'
        value=copy.deepcopy(self.global_result)
        value['claim_review']=[{'id':'S1','decision':'dismiss','reason':'It is redundant.', 'test':'Source constraints imply it.'}]
        value['issues']=[{'id':'S1','source_quote':'x be real and nonzero','problem':'Contradictory repair.',
                          'hint':'Remove it.','test':'Would conflict with the dismissal.'}]
        with self.assertRaisesRegex(ValueError,'dismissed'):light.parse_global(value,self.rows,self.source,checks,self.scenario)

    def test_incomplete_local_audit_or_source_insufficiency_is_not_implicit_keep(self):
        self.assertEqual(light.feedback_from(self.source,self.global_result,self.rows,False)['verdict'],'uncertain')
        value=copy.deepcopy(self.global_result)
        value['global_checks']['source_sufficiency']['status']='fail'
        feedback=light.feedback_from(self.source,value,self.rows)
        self.assertEqual(feedback['verdict'],'uncertain')
        self.assertEqual(feedback['issues'],[])
        self.assertEqual(light.feedback_from(dict(self.source,source_status='ambiguous'),self.global_result,self.rows)['verdict'],'uncertain')

    def test_unresolved_source_issue_cannot_be_erased_by_global_review(self):
        with self.assertRaises(ValueError):light.parse_global(self.global_result,self.rows,dict(self.source,source_status='ambiguous'),[],self.scenario)

    def test_separate_field_mentions_are_not_mistaken_for_a_replacement_model(self):
        self.assertTrue(light.commentary_ok([],['Check objects_and_variables.','Keep correct domains_and_ranges.','Review the objective.']))
        self.assertFalse(light.commentary_ok([],['objects_and_variables: variables','domains_and_ranges: real values','objective: full target']))

    def test_feedback_rejects_full_model_and_keeps_only_local_text(self):
        value=copy.deepcopy(self.global_result)
        value['guidance']=[self.draft]
        with self.assertRaises(ValueError):light.parse_global(value,self.rows,self.source,[],self.scenario)
        public=light.feedback_from(self.source,self.global_result,self.rows)
        self.assertEqual(set(public),{'verdict','issues','guidance'})
        self.assertNotIn('global_checks',json.dumps(public))
        self.assertNotIn('facts',json.dumps(public))


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='.light-audit-test-',dir=light.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.out=self.root/light.DIRECTORY;self.out.mkdir()
        (self.out/'protocol.json').write_text('{}',encoding='utf-8')
        self.p={'teacher':{'model':light.pilot.TEACHER_MODEL,'endpoint':light.pilot.ENDPOINT,
                          'response_format':{'type':'json_object'},'max_tokens':{'probe':64,'source':1536,'local':1024,'global':2048},
                          'maximum_calls':200,'budget_cny':'20.0','input_price':'9.0','output_price':'27.0'}}
        self.msg=[{'role':'system','content':'Return JSON only.'}]

    def response(self,text='{"ready":true}',tokens=4,model=None):
        data={'model':model or light.pilot.TEACHER_MODEL,'id':'synthetic',
              'choices':[{'message':{'content':text},'finish_reason':'stop'}],
              'usage':{'prompt_tokens':10,'completion_tokens':tokens}}
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps(data).encode()
        return Response()

    def test_json_mode_and_pre_request_journal_are_used(self):
        def request(req,timeout):
            self.assertTrue((self.out/'teacher_attempts.jsonl').exists())
            body=json.loads(req.data)
            self.assertEqual(body['response_format'],{'type':'json_object'})
            return self.response()
        with patch.object(light.urllib.request,'urlopen',side_effect=request):
            row=light.request(self.root,self.p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
        self.assertEqual(row['request_status'],'success')
        self.assertNotIn('SYNTHETIC_PRIVATE',(self.out/'teacher_raw.jsonl').read_text(encoding='utf-8'))

    def test_successful_units_reuse_same_record_without_paid_repeat(self):
        with patch.object(light.urllib.request,'urlopen',return_value=self.response()) as call:
            a=light.request(self.root,self.p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
            b=light.request(self.root,self.p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
            self.assertEqual(a,b);self.assertEqual(call.call_count,1)
            with self.assertRaisesRegex(RuntimeError,'Continuation input differs'):
                light.request(self.root,self.p,'probe',-1,'probe',[{'role':'system','content':'Different'}],'SYNTHETIC_PRIVATE')

    def test_failure_does_not_echo_credentials_or_retry_an_attempt(self):
        with patch.object(light.urllib.request,'urlopen',side_effect=RuntimeError('SYNTHETIC_PRIVATE')) as call:
            with self.assertRaises(RuntimeError) as err:light.request(self.root,self.p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
            self.assertNotIn('SYNTHETIC_PRIVATE',str(err.exception))
            with self.assertRaisesRegex(RuntimeError,'do not resend'):light.request(self.root,self.p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
            self.assertEqual(call.call_count,1)
        self.assertNotIn('SYNTHETIC_PRIVATE',(self.out/'teacher_failures.jsonl').read_text(encoding='utf-8'))

    def test_blank_content_is_failed_validation_not_resampling(self):
        with patch.object(light.urllib.request,'urlopen',return_value=self.response('   ')) as call:
            row=light.request(self.root,self.p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
            result=light.validated(row,lambda x:x)
            self.assertFalse(result['valid']);self.assertEqual(call.call_count,1)

    def test_budget_is_reserved_before_a_new_request(self):
        p=copy.deepcopy(self.p);p['teacher']['budget_cny']='0.000001'
        with patch.object(light.urllib.request,'urlopen') as call:
            with self.assertRaisesRegex(RuntimeError,'reservation budget'):light.request(self.root,p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
            call.assert_not_called()

    def test_completed_requests_release_their_unused_reservations(self):
        p=copy.deepcopy(self.p);p['teacher']['budget_cny']='0.0138'
        with patch.object(light.urllib.request,'urlopen',return_value=self.response()) as call:
            for i in range(5):light.request(self.root,p,f'probe{i}',i,'probe',self.msg,'SYNTHETIC_PRIVATE')
            self.assertEqual(call.call_count,5)
        rows=light.pilot.load_jsonl(self.out/'teacher_attempts.jsonl')
        self.assertEqual(Decimal(rows[-1]['pending_reservation_cny']),Decimal(0))
        self.assertGreater(Decimal(rows[-1]['spent_usage_estimate_cny']),Decimal(0))

    def test_failed_pending_request_keeps_its_reservation(self):
        p=copy.deepcopy(self.p);p['teacher']['budget_cny']='0.0138'
        light.pilot.append_jsonl(self.out/'teacher_attempts.jsonl',{'unit_id':'unresolved','reserved_cost_bound_cny':'0.012'})
        with patch.object(light.urllib.request,'urlopen') as call:
            with self.assertRaisesRegex(RuntimeError,'reservation budget'):
                light.request(self.root,p,'new',1,'probe',self.msg,'SYNTHETIC_PRIVATE')
            call.assert_not_called()

    def test_wrong_model_is_saved_and_not_silently_accepted(self):
        with patch.object(light.urllib.request,'urlopen',return_value=self.response(model='other')):
            with self.assertRaises(RuntimeError):light.request(self.root,self.p,'probe',-1,'probe',self.msg,'SYNTHETIC_PRIVATE')
        self.assertEqual(light.pilot.load_jsonl(self.out/'teacher_raw.jsonl')[0]['request_status'],'model_or_budget_mismatch')


if __name__=='__main__':unittest.main()
